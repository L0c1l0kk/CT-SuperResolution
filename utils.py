import warnings

import numpy as np
import SimpleITK as sitk
import trimesh, vtk, os, tqdm, math, shutil
import pyvista as pv
import nibabel as nib
from skimage import measure
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd

from totalsegmentator.python_api import totalsegmentator
from totalsegmentator.alignment import undo_canonical
from totalsegmentator.map_to_binary import class_map, class_map_5_parts, map_taskid_to_partname_ct
import totalsegmentator.nnunet as ts_nnunet

from vtkmodules.util.numpy_support import vtk_to_numpy, numpy_to_vtk, numpy_to_vtkIdTypeArray


from config import HFValid, HFValid_pred_path, TARGETS, FISCHER_TARGETS, TS_FISCHER_MAP, Fischer, Fischer_pred_path

def stl_to_ct_mask(stl_path, ct_path=None, ct_image=None):
    
    if ct_image is None and ct_path is None:
        raise ValueError("Either ct_path or ct_image must be provided.")
    
    mesh=trimesh.load_mesh(stl_path, file_type='stl')
    if mesh.is_empty:
        raise ValueError(f"Mesh is empty: {stl_path}")
    
    if not mesh.is_watertight:
        raise ValueError(
            "The STL mesh is not watertight. "
        )
    
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    
    if ct_image is None:
        ct_image=sitk.ReadImage(ct_path)
    
    size=np.asarray(ct_image.GetSize())
    spacing=np.asarray(ct_image.GetSpacing())
    origin=np.asarray(ct_image.GetOrigin())
    direction=np.asarray(ct_image.GetDirection()).reshape(3, 3)
    
    #conversion matrix and index coordinates
    physical_to_index_matrix = np.linalg.inv(direction) @ np.diag(1 / spacing)
    
    index_vertices = (vertices - origin) @ physical_to_index_matrix.T
    
    if(index_vertices.min() < 0 or index_vertices.max() >= size).any():
        warnings.warn(
            "Some vertices are outside the CT image bounds. "
            "The resulting mask may be incomplete."
        )
    
    #vtk points and faces
    vtk_points = vtk.vtkPoints()
    vtk_points.SetNumberOfPoints(len(index_vertices))
    vtk_points.SetData(numpy_to_vtk(index_vertices, deep=True))
    
    n_faces=len(mesh.faces)
    offsets=np.arange(0, n_faces * 3+1, 3, dtype=np.int64)
    connectivity=np.asarray(mesh.faces, dtype=np.int64).flatten()
    
    vtk_faces=vtk.vtkCellArray()
    vtk_faces.SetData(
        numpy_to_vtkIdTypeArray(offsets, deep=True),
        numpy_to_vtkIdTypeArray(connectivity, deep=True)
    )
    vtk_mesh=vtk.vtkPolyData()
    vtk_mesh.SetPoints(vtk_points)
    vtk_mesh.SetPolys(vtk_faces)
    
    # Create a unit-spaced grid in index coordinates.
    reference = vtk.vtkImageData()
    reference.SetDimensions(*[int(v) for v in size])
    reference.SetOrigin(0, 0, 0)
    reference.SetSpacing(1, 1, 1)
    reference.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    
    vtk_to_numpy(
        reference.GetPointData().GetScalars()
    ).fill(1)
    
    poly_to_stencil = vtk.vtkPolyDataToImageStencil()
    poly_to_stencil.SetInputData(vtk_mesh)
    poly_to_stencil.SetOutputOrigin(0, 0, 0)
    poly_to_stencil.SetOutputSpacing(1, 1, 1)
    poly_to_stencil.SetOutputWholeExtent(reference.GetExtent())
    poly_to_stencil.Update()
    
    stencil = vtk.vtkImageStencil()
    stencil.SetInputData(reference)
    stencil.SetStencilConnection(
        poly_to_stencil.GetOutputPort()
    )
    stencil.ReverseStencilOff()
    stencil.SetBackgroundValue(0)
    stencil.Update()
    
    result = vtk_to_numpy(
        stencil.GetOutput().GetPointData().GetScalars()
    ).reshape(size[2], size[1], size[0])
    
    result_image=sitk.GetImageFromArray(result.astype(np.uint8))
    result_image.CopyInformation(ct_image)

    return result_image


def image_to_mesh(img: sitk.Image, level=0.5):
    """Marching cubes on a SimpleITK image -> trimesh in physical (LPS, mm) coordinates."""
    vol = sitk.GetArrayFromImage(img).astype(np.float32)   # (z, y, x)
    pad_value = vol.min() if level == 0 else 0.0           # SDF: pad with "outside" (most negative or positive depends on your sign convention, see note)
    vol = np.pad(vol, 1, constant_values=pad_value)
    verts_zyx, faces, _, _ = measure.marching_cubes(vol, level=level)
    idx_xyz = verts_zyx[:, ::-1] - 1.0                     # undo padding, reorder to (x, y, z)

    spacing = np.array(img.GetSpacing())
    origin = np.array(img.GetOrigin())
    D = np.array(img.GetDirection()).reshape(3, 3)
    verts_mm = origin + (idx_xyz * spacing) @ D.T
    return trimesh.Trimesh(verts_mm, faces, process=False)

def vertex_lattice_check(stl_path, nrrd_path, stl_is_ras=False, eps=0.03):
    img = sitk.ReadImage(nrrd_path)
    v = np.asarray(trimesh.load_mesh(stl_path).vertices, dtype=float).copy()
    if stl_is_ras:
        v[:, :2] *= -1  # RAS -> LPS

    spacing = np.array(img.GetSpacing())
    origin = np.array(img.GetOrigin())
    D = np.array(img.GetDirection()).reshape(3, 3)

    # physical -> continuous index (x, y, z); integer index = voxel centre
    idx = ((v - origin) @ D) / spacing

    # sanity: are the vertices inside the volume at all?
    size = np.array(img.GetSize())
    inside = np.all((idx > -0.5) & (idx < size - 0.5), axis=1).mean()

    frac = idx % 1.0
    on_centre = (frac < eps) | (frac > 1 - eps)   # fractional part ~ 0
    on_mid = np.abs(frac - 0.5) < eps             # fractional part ~ 0.5
    on_lattice = on_centre | on_mid

    all3 = on_lattice.all(axis=1).mean()
    one_mid = ((on_mid.sum(axis=1) == 1) & (on_centre.sum(axis=1) == 2)).mean()
    chance = (4 * eps) ** 3                       # expected if fractional parts were uniform

    print(f"vertices inside volume:                {inside:.3f}")
    print(f"all 3 axes on {{0, 0.5}} lattice:         {all3:.3f}  (chance ~ {chance:.4f})")
    print(f"exactly one axis at 0.5, two at 0:     {one_mid:.3f}")
    for ax, name in enumerate("xyz"):
        h, _ = np.histogram(frac[:, ax], bins=10, range=(0, 1))
        print(f"axis {name} fractional-part histogram:", (h / h.sum()).round(3)) 

def _closest_distances(mesh_pv: pv.PolyData, pts: np.ndarray) -> np.ndarray:
    # exact point-to-triangle distances
    _, closest = mesh_pv.find_closest_cell(pts, return_closest_point=True)
    return np.linalg.norm(pts - closest, axis=1)

def nnunet_model_dir(dataset, trainer="nnUNetTrainer", plans="nnUNetPlans",
                     configuration="3d_fullres", results_root=None):
    """<nnUNet_results>/<dataset>/<trainer>__<plans>__<configuration>"""
    root = Path(results_root if results_root is not None else os.environ["nnUNet_results"])
    return root / dataset / f"{trainer}__{plans}__{configuration}"



def _prediction_dirs(pred_dir: Path, trainer=None, plans=None, config=None) -> dict[str, Path]:
    """{group name: folder with predictions}. nnU-Net layout -> one group per fold,
    otherwise the folder itself as a single group called 'test'."""
    if(trainer is not None and plans is not None and config is not None):
        root=Path(os.environ["nnUNet_results"])
        pred_dir=root / pred_dir / f"{trainer}__{plans}__{config}"
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"Prediction directory not found: {pred_dir}")
    fold_dirs = sorted(pred_dir.glob("fold_*/validation"))
    if fold_dirs:
        return {d.parent.name: d for d in fold_dirs}
    return {"test": pred_dir}


def evaluate_folds(pred_dir, subjects_dir=None, trainer=None, plans=None, config=None, **metric_kwargs) -> pd.DataFrame:
    """Runs calculate_metrics on every prediction (any label > 0 counts as femur).

    The GT STL of a case is <subjects_dir>/<case>/<case>.stl (default: HFValid/Subjects).
    metric_kwargs are forwarded to calculate_metrics (level, n_points, tolerances_mm, seed).
    nnunet_kwargs:
        trainer, plans, config names

    Returns a DataFrame: fold, case, assd_mm, hd95_mm, surface_dice_<tol>mm
    If all predictions sit in pred_dir, no fold column is returned. If pred_dir contains fold_*/validation, the fold column is included.
    """
    subjects = Path(subjects_dir) if subjects_dir is not None else Path(HFValid) / "Subjects"

    rows = []
    for group, d in _prediction_dirs(Path(pred_dir), trainer=trainer, plans=plans, config=config).items():
        files = sorted(d.glob("*.nii.gz"))
        if not files:
            warnings.warn(f"{group}: no *.nii.gz predictions in {d}")
        for f in tqdm.tqdm(files,desc=f"Evaluating fold {group}") :
            case = f.name.removesuffix(".nii.gz")
            row = {"fold": group, "subject_id": case.removeprefix("Pat")}
            try:
                mask = sitk.Cast(sitk.ReadImage(str(f)) > 0, sitk.sitkUInt8)
                m = calculate_metrics(mask, subjects / case / f"{case}.stl", **metric_kwargs)
                row["assd_mm"] = float(m["assd_mm"])
                row["hd95_mm"] = float(m["hd95_mm"])
                for tol, val in m["surface_dice"].items():
                    row[f"surface_dice_{float(tol):g}mm"] = float(val)
            except Exception as e:
                warnings.warn(f"{group} {case}: metrics failed ({e!r})")
            rows.append(row)

    df=pd.DataFrame(rows).sort_values(["fold", "subject_id"]).reset_index(drop=True)
    df["subject_id"] = df["subject_id"].astype(int)
    if(all(df["fold"] == "test")):
        df.drop(columns="fold", inplace=True)
    return df


def _title(col: str) -> str:
    if col.startswith("surface_dice_"):
        return f"Surface Dice @ {col.removeprefix('surface_dice_').removesuffix('mm')} mm"
    return {"assd_mm": "ASSD [mm]",
            "hd95_mm": "HD95 [mm]"}.get(col, col)


def plot_metrics(df: pd.DataFrame, out_path=None, by: str = "fold", pooled: bool | None = None):
    """One panel per metric: box + per-patient points for each value of `by` (default: fold).
    pooled: also draw an 'all' box over every row. Default: only when by == 'fold'."""
    if by not in df.columns:
        raise KeyError(f"'{by}' is not a column of df (columns: {list(df.columns)})")
    if pooled is None:
        pooled = by == "fold"
    skip = {"fold", "subject_id", by}
    cols = [c for c in df.select_dtypes("number").columns if c not in skip]
    names = list(df[by].dropna().unique())
    show_all = pooled and len(names) > 1
    labels = [str(n) for n in names] + (["all"] if show_all else [])

    ncols = 2
    nrows = math.ceil(len(cols) / ncols)
    panel_w = max(6.5, 0.8 * len(labels) + 1.5)  # grow with the number of boxes
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_w * ncols, 4.5 * nrows), squeeze=False)
    rng = np.random.default_rng(0)

    for ax, col in zip(axes.ravel(), cols):
        groups = [df.loc[df[by] == n, col].dropna().to_numpy(float) for n in names]
        if show_all:
            groups.append(df[col].dropna().to_numpy(float))
        ax.boxplot(groups, showmeans=True, showfliers=False)
        for x, g in enumerate(groups, 1):
            if show_all and x == len(groups):
                continue  # no points on the pooled box
            ax.scatter(x + rng.uniform(-0.15, 0.15, len(g)), g, s=12, alpha=0.5, color="k", zorder=3)
        ax.set_xticks(range(1, len(groups) + 1), labels,
                      rotation=45, ha="right", rotation_mode="anchor")
        title = _title(col)
        if show_all and len(groups[-1]):
            title += f"\nall: {groups[-1].mean():.3f} ± {groups[-1].std():.3f} (n={len(groups[-1])})"
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)

    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    return fig

def show_nnunet_progress(
    dataset,
    trainer="nnUNetTrainer_250epochs",
    plans="nnUNetPlans_CTonly",
    configuration="3d_fullres",
    results_dir=None,
    folds=None,
):
    if results_dir is None:
        results_dir = os.environ.get("nnUNet_results")
        if results_dir is None:
            raise ValueError("Specify results_dir or set nnUNet_results.")

    model_dir = (
        Path(results_dir) / dataset
        / f"{trainer}__{plans}__{configuration}"
    )

    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    if folds is None:
        folds = sorted(
            int(p.name.split("_")[1])
            for p in model_dir.glob("fold_*")
            if p.is_dir() and p.name.split("_")[1].isdigit()
        )

    if not folds:
        raise FileNotFoundError("No folds found.")

    images = []
    for fold in folds:
        path = model_dir / f"fold_{fold}" / "progress.png"
        images.append(
            Image.open(path).convert("RGB") if path.exists() else None
        )

    # Match figure dimensions to the progress image aspect ratio
    valid_images = [im for im in images if im is not None]
    if valid_images:
        aspect = valid_images[0].width / valid_images[0].height
    else:
        aspect = 2.0

    panel_width = 6
    n = len(folds)

    fig, axes = plt.subplots(
        1, n,
        figsize=(panel_width * n, panel_width / aspect / 0.94),
        squeeze=False
    )

    fig.subplots_adjust(
        left=0, right=1,
        bottom=0, top=0.94,
        wspace=0
    )

    for i, (ax, fold, img) in enumerate(zip(axes[0], folds, images)):
        if img is not None:
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, "progress.png not found",
                    ha="center", va="center")

        ax.axis("off")
        fig.text(
            (i + 0.5) / n, 0.985,
            f"Fold {fold}",
            ha="center", va="top",
            fontsize=12
        )

    return fig, axes

def calculate_metrics(
    pred: sitk.Image,          # binary mask, probability map, or signed distance
    gt_stl_path,
    stl_is_ras=False,          # True if the STL is in RAS (3D Slicer export)
    level=0.5,
    n_points=100_000,
    tolerances_mm=(0.5, 1.0),
    seed=0,
):
    """
    Calculate metrics between a prediction image and a ground truth mesh.
    Returns a dictionary with the following keys:
        - "assd_mm": Average symmetric surface distance in mm.
        - "hd95_mm": 95th percentile of the Hausdorff distance in mm
        - "surface_dice": Dictionary with surface Dice coefficients for each tolerance in `tolerances_mm`.
    """
    if not (sitk.GetArrayViewFromImage(pred) > level).any():
        raise ValueError("Prediction has no foreground.")

    gt_mesh = trimesh.load_mesh(gt_stl_path, force="mesh")
    if stl_is_ras:
        gt_mesh.vertices[:, :2] *= -1                      # RAS -> LPS

    pred_mesh = image_to_mesh(pred, level=level)

    offset = np.linalg.norm(gt_mesh.bounds.mean(axis=0) - pred_mesh.bounds.mean(axis=0))
    if offset > 30:
        warnings.warn(f"GT and prediction are {offset:.0f} mm apart; check RAS/LPS and origin.")

    pts_gt, _ = trimesh.sample.sample_surface(gt_mesh, n_points, seed=seed)
    pts_pred, _ = trimesh.sample.sample_surface(pred_mesh, n_points, seed=seed)

    gt_pv = pv.wrap(gt_mesh)       # trimesh -> pyvista
    pred_pv = pv.wrap(pred_mesh)
    d_gt_to_pred = _closest_distances(pred_pv, pts_gt)
    d_pred_to_gt = _closest_distances(gt_pv, pts_pred)

    assd = 0.5 * (d_gt_to_pred.mean() + d_pred_to_gt.mean())
    hd95 = max(np.percentile(d_gt_to_pred, 95), np.percentile(d_pred_to_gt, 95))

    a_gt, a_pred = gt_mesh.area, pred_mesh.area
    surface_dice = {
        tau: float((a_gt * np.mean(d_gt_to_pred <= tau) + a_pred * np.mean(d_pred_to_gt <= tau))
                   / (a_gt + a_pred))
        for tau in tolerances_mm
    }
    return {"assd_mm": float(assd), "hd95_mm": float(hd95), "surface_dice": surface_dice}


   # extend for other bones

_total_inv = {n: i for i, n in class_map["total"].items()}        # name -> global label
_where = {n: (part, idx) for part, cmap in class_map_5_parts.items()
          for idx, n in cmap.items()}                              # name -> (sub-model, channel)
_tid_of_part = {v: k for k, v in map_taskid_to_partname_ct.items()}


def _to_original_orientation(data, affine, img_orig):
    """Wrap `data` (TotalSegmentator's canonical orientation) as NIfTI and undo the reorientation."""
    return undo_canonical(nib.Nifti1Image(data, affine), img_orig)


def run_total_with_probs(nifti_path, out_prefix, device, targets, work_dir):
    """Standard full `total` run (1.5 mm model, no roi_subset) that also captures its 1.5 mm data.

    Two internals of `totalsegmentator.nnunet` are hooked for the duration of the call:
      * nnUNetv2_predict: probabilities are saved only for the sub-model(s) containing `targets`
        (with a single path every sub-model would overwrite the previous one's file).
      * change_spacing:   captures the CT as resampled to 1.5 mm and the merged 1.5 mm label map
                          just before TotalSegmentator upsamples it to the original grid.

    The full-resolution segmentation is written to `out_prefix` as usual.

    Returns {"image": nib image, "labels": nib image, "probs": {target: nib image}}, all on the
    1.5 mm grid, in the orientation of the input, each carrying its own affine.
    `work_dir` only holds temporary probability files, which are removed again.
    """
    work_dir = Path(work_dir)
    wanted = {}   # task id -> [(name, channel)]
    for t in targets:
        part, ch = _where[t]
        wanted.setdefault(_tid_of_part[part], []).append((t, ch))
    prob_files = {tid: work_dir / f"probs_{tid}.npz" for tid in wanted}

    captured = {}
    orig_predict, orig_resample = ts_nnunet.nnUNetv2_predict, ts_nnunet.change_spacing

    def predict_hook(dir_in, dir_out, task_id, *args, save_probabilities_path=None, **kwargs):
        return orig_predict(dir_in, dir_out, task_id, *args,
                            save_probabilities_path=prob_files.get(task_id), **kwargs)

    def resample_hook(img_in, new_spacing=1.25, target_shape=None, *args, **kwargs):
        result = orig_resample(img_in, new_spacing, target_shape, *args, **kwargs)
        if target_shape is None:                 # forward call: CT -> 1.5 mm
            captured.setdefault("image", result)
        else:                                    # back call: merged 1.5 mm labels -> original grid
            # copy the data now; img_in may be backed by a temp file that TotalSegmentator deletes
            captured["labels"] = np.asarray(img_in.get_fdata()).astype(np.uint8)
        return result

    ts_nnunet.nnUNetv2_predict, ts_nnunet.change_spacing = predict_hook, resample_hook
    try:
        totalsegmentator(input=nifti_path, output=out_prefix, ml=True, device=device, quiet=True)
    finally:
        ts_nnunet.nnUNetv2_predict, ts_nnunet.change_spacing = orig_predict, orig_resample

    if "image" not in captured or "labels" not in captured:
        raise RuntimeError("Could not capture TotalSegmentator's 1.5 mm data; the hooks target "
                           "`totalsegmentator.nnunet.change_spacing`, check the installed version.")

    img_orig = nib.load(nifti_path)
    image, labels_xyz = captured["image"], captured["labels"]
    if labels_xyz.shape != image.shape:
        raise ValueError(f"Label map {labels_xyz.shape} does not match 1.5 mm image {image.shape}.")

    result = {
        "image": undo_canonical(image, img_orig),
        "labels": _to_original_orientation(labels_xyz, image.affine, img_orig),
        "probs": {},
    }
    for tid, items in wanted.items():
        try:
            with np.load(prob_files[tid]) as npz:
                probs = npz["probabilities"]                       # (channels, z, y, x)
            for name, ch in items:
                prob_xyz = np.ascontiguousarray(probs[ch].transpose(2, 1, 0), dtype=np.float32)
                if prob_xyz.shape != image.shape:
                    raise ValueError(f"{name}: probabilities {prob_xyz.shape} do not match "
                                     f"1.5 mm image {image.shape}.")
                result["probs"][name] = _to_original_orientation(prob_xyz, image.affine, img_orig)
            del probs
        finally:
            prob_files[tid].unlink(missing_ok=True)
            prob_files[tid].with_suffix(".pkl").unlink(missing_ok=True)
    return result

def _nib_to_sitk(nib_img: nib.Nifti1Image) -> sitk.Image:
    data = np.asanyarray(nib_img.dataobj)
    sitk_img = sitk.GetImageFromArray(np.transpose(data, (2, 1, 0)))

    affine = nib_img.affine.copy()
    affine[:2, :] *= -1

    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    direction = affine[:3, :3] / spacing
    origin = affine[:3, 3]

    sitk_img.SetSpacing(spacing.tolist())
    sitk_img.SetOrigin(origin.tolist())
    sitk_img.SetDirection(direction.flatten().tolist())

    return sitk_img

def ts_predict_hfvalid(subject_ids: list[int] | str, device: str = "gpu", output_dir: str = HFValid_pred_path):
    """Run TotalSegmentator (standard 1.5 mm `total` model) on HFValid subjects.

    Written to <output_dir>/<subject>/:
        ml_segmentation.nii            full-res multilabel segmentation (TotalSegmentator output)
        image_1p5mm.nii.gz             CT as resampled for the model
        ml_segmentation_1p5mm.nii.gz   merged 1.5 mm label map, before upsampling
      and for each femur found:
        <femur>.nii                    full-res binary mask
        <femur>_mask_1p5mm.nii.gz      1.5 mm binary mask
        <femur>_prob_1p5mm.nii.gz      1.5 mm probability map
    All 1.5 mm files are NIfTI in the input's orientation, so SimpleITK aligns them by geometry.
    """
    subjects_dir = os.path.join(HFValid, "Subjects")
    if isinstance(subject_ids, str):
        if subject_ids.lower() != "all":
            raise ValueError(f"Invalid subject_ids string: {subject_ids}. Use 'all' or a list of integers.")
        available_subjects = os.listdir(subjects_dir)
        if len(available_subjects) != 101:
            raise ValueError("Missing patients. Check the data.")
    else:
        subjects = {f"Pat{i:03d}" for i in subject_ids}
        available_subjects = subjects & set(os.listdir(subjects_dir))
        if not available_subjects:
            raise ValueError(f"No patients found in {subjects_dir}. Check the path.")
        if available_subjects != subjects:
            raise ValueError(f"Missing patients: {subjects - available_subjects}")

    femur_labels = {name: _total_inv[name] for name in TARGETS}

    for subject in tqdm.tqdm(sorted(available_subjects), desc="TotalSegmentator predictions"):
        subject_dir = os.path.join(subjects_dir, subject)
        out_dir = os.path.join(output_dir, subject)
        os.makedirs(out_dir, exist_ok=True)

        # Convert NRRD to NIfTI
        image = sitk.ReadImage(os.path.join(subject_dir, f"{subject}.nrrd"))
        nifti_path = os.path.join(subject_dir, f"{subject}.nii.gz")
        sitk.WriteImage(image, nifti_path)

        lowres = run_total_with_probs(nifti_path, os.path.join(out_dir, "ml_segmentation"),
                                      device, TARGETS, out_dir)
        nib.save(lowres["image"], os.path.join(out_dir, "image_1p5mm.nii.gz"))
        nib.save(lowres["labels"], os.path.join(out_dir, "ml_segmentation_1p5mm.nii.gz"))

        segmentation = sitk.ReadImage(os.path.join(out_dir, "ml_segmentation.nii"))
        seg_array = sitk.GetArrayFromImage(segmentation)
        lowres_array = np.asanyarray(lowres["labels"].dataobj)

        if (~np.isin(seg_array, [0, *femur_labels.values()])).any():
            warnings.warn(f"Other labels are present for {subject}.")

        found = [name for name, label in femur_labels.items() if (seg_array == label).any()]
        if not found:
            warnings.warn(f"No femur found for {subject}.")
        elif len(found) > 1:
            warnings.warn(f"Both femur left and right masks are present for {subject}. Check the segmentation.")

        for name in found:
            label = femur_labels[name]

            mask = sitk.GetImageFromArray((seg_array == label).astype(np.uint8))
            mask.CopyInformation(segmentation)
            sitk.WriteImage(mask, os.path.join(out_dir, f"{name}.nii"))

            lowres_mask = nib.Nifti1Image((lowres_array == label).astype(np.uint8), lowres["labels"].affine)
            nib.save(lowres_mask, os.path.join(out_dir, f"{name}_mask_1p5mm.nii.gz"))
            nib.save(lowres["probs"][name], os.path.join(out_dir, f"{name}_prob_1p5mm.nii.gz"))

# ------------------------ INFERENCE ON FISCHER, this is the part that could be packaged as a standalone pipeline with the model weights ------------------------            

def crop_bone(ct_image: sitk.Image, coarse_mask: sitk.Image, margin_factor: float=0.1, min_margin: int=15) -> tuple(sitk.Image, sitk.Image):
    """Crop the CT image and coarse mask to the bounding box of the bone, with a margin.
    The margin is computed as a fraction of the bounding box size, but at least `min_margin` milimeters in each direction. The bounding box is computed from the coarse mask.
    Returns the cropped CT image and the cropped coarse mask.
    """
    
    stats=sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(coarse_mask)
    bbox=stats.GetBoundingBox(1)
    
    index=np.array(bbox[:3])
    size=np.array(bbox[3:])
    spacing=np.array(ct_image.GetSpacing())
    
    min_margin_voxels=np.ceil(min_margin/spacing)
    translations=np.maximum(np.ceil(size*2*margin_factor),2*min_margin_voxels).astype(int)
    size=size+translations
    start=np.maximum(index-translations//2,0)
    end=np.minimum(start+size,np.asarray(ct_image.GetSize()))
    size=end-start
    
    cropped_mask=sitk.RegionOfInterest(coarse_mask,size=size.tolist(),index=start.tolist())
    cropped_ct=sitk.RegionOfInterest(ct_image,size=size.tolist(),index=start.tolist())
    
    return cropped_mask, cropped_ct

def ts_predict_inf(
    subject_ids: list[int] | str,
    images_dir: str = os.path.join(Fischer, "lower_extremity_ct", "imagesTr"),
    labels_dir: str = os.path.join(Fischer, "lower_extremity_ct", "labelsTr"),
    target_bones: list[str] | list[int] = FISCHER_TARGETS,
    device: str = "gpu",
    output_dir: str = Fischer_pred_path,
    overwrite: bool = False,
) -> str:
    r"""Run TotalSegmentator (standard 1.5 mm `total` model) for inference, primarily designed for Fischer lower-extremity CT.
    if target_bones is a list of strings, it must be a subset of the 104 TotalSegmentator bone names (see class_map["total"]).
    if target_bones is a list of integers, it must be a subset of the 104 TotalSegmentator bone labels (see class_map["total"].values()).

    Written to \<output_dir\>/imagesTs/:
        \<subject_id>\_\<bone_id>\_0001.nii.gz                       per-subject per-bone coarse masks (TotalSegmentator output)
        \<subject_id>\_\<bone_id>\_0000.nii.gz                       original CT image for each subject and bone

    The coarse mask is binary (0/1) and holds one bone: target_bones[k] of subject s is case
    s_k. Empty masks (TotalSegmentator found nothing) are written too, so the
    numbering stays complete. Subjects whose files all exist are skipped unless overwrite=True.
    """
    
    if isinstance(subject_ids, str):
        if subject_ids.lower() != "all":
            raise ValueError(f"Invalid subject_ids string: {subject_ids}. Use 'all' or a list of integers.")
        available_subjects = [f.name.removesuffix("_0000.nii.gz") for f in Path(images_dir).glob("*_0000.nii.gz")]
        if len(available_subjects) != 30:
            raise ValueError("Missing patients. Check the data.")
    else:
        subjects = {f"{i:03d}" for i in subject_ids}
        available_subjects = subjects & {f.name.removesuffix("_0000.nii.gz") for f in Path(images_dir).glob("*_0000.nii.gz")}
        if not available_subjects:
            raise ValueError(f"No patients found in {images_dir}. Check the path.")
        if available_subjects != subjects:
            raise ValueError(f"Missing patients: {subjects - available_subjects}")

    if not len({f.name.removesuffix(".nii.gz") for f in Path(labels_dir).glob("*.nii.gz")} & set(available_subjects))==len(available_subjects):
        raise ValueError(f"Missing labels in {labels_dir}")

    n_bones = len(target_bones)
    label_indices = [_total_inv[name] for name in target_bones] if isinstance(target_bones[0], str) else target_bones
    out_dir = os.path.join(output_dir, "imagesTs")
    os.makedirs(out_dir, exist_ok=True)

    for subject in tqdm.tqdm(sorted(available_subjects), desc="TotalSegmentator predictions"):
        ct_path = os.path.join(images_dir, f"{subject}_0000.nii.gz")
        case_ids = [f"{subject}_{k:03d}" for k in label_indices]
        mask_paths = [os.path.join(out_dir, f"{c}_0001.nii.gz") for c in case_ids]
        ct_copies = [os.path.join(out_dir, f"{c}_0000.nii.gz") for c in case_ids]
        if not overwrite and all(os.path.exists(p) for p in mask_paths + ct_copies):
            continue  # TotalSegmentator is the expensive part: resume instead of redoing it

        pred = totalsegmentator(input=ct_path, output=None, ml=True, device=device, quiet=True)
        pred=_nib_to_sitk(pred)

        # nib -> sitk conversions are an easy place to flip/transpose axes: compare with the CT
        ct = sitk.ImageFileReader()
        ct.SetFileName(ct_path)
        ct.ReadImageInformation()
        if (tuple(pred.GetSize()) != tuple(ct.GetSize())
                or not np.allclose(pred.GetSpacing(), ct.GetSpacing(), atol=1e-3)
                or not np.allclose(pred.GetOrigin(), ct.GetOrigin(), atol=1e-3)
                or not np.allclose(pred.GetDirection(), ct.GetDirection(), atol=1e-3)):
            warnings.warn(f"{subject}: TotalSegmentator output and CT are not on the same grid "
                          f"(size {pred.GetSize()} vs {ct.GetSize()}, ...) -> subject skipped")
            continue

        pred_arr = sitk.GetArrayFromImage(pred)
        ct = sitk.ReadImage(ct_path)  # read for cropping
        empty = []
        
        for name, idx, mask_path, ct_copy_path in zip(target_bones, label_indices, mask_paths, ct_copies):
            mask_arr = (pred_arr == idx).astype(np.uint8)
            if not mask_arr.any():
                empty.append(name)
            
            mask = sitk.GetImageFromArray(mask_arr)
            mask.CopyInformation(pred)
            mask, ct = crop_bone(ct, mask)
            sitk.WriteImage(mask, mask_path, useCompression=True)
            sitk.WriteImage(ct, ct_copy_path, useCompression=True)
        if empty:
            tqdm.tqdm.write(f"{subject}: no TotalSegmentator voxels for {empty} (empty masks written)")
            
    return out_dir

import re

def return_subject_bone(fn:str)->tuple[int,str]:
    """Extract subject id and bone name from a filename like 001_001.nii.gz"""
    m = re.match(r"(\d{3})_(\d{3})\.nii\.gz$", fn)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {fn}")
    subject_id = int(m.group(1))
    bone_id = class_map["total"][int(m.group(2))]
    return subject_id, bone_id

def query_prediction(pred_dir:str, subject:int, bone:str|int, ts:bool=False) -> str:
    """Return the path to the prediction file for a given subject and bone."""
    bone_idx = _total_inv[bone] if isinstance(bone, str) else bone
    pred_path = Path(pred_dir) / f"{subject:03d}_{bone_idx:03d}.nii.gz" if not ts else Path(pred_dir) / f"{subject:03d}_{bone_idx:03d}_0001.nii.gz"
    if not pred_path.exists():
        raise FileNotFoundError(f"Prediction file not found: {pred_path}")
    return str(pred_path)

def calculate_stats(pred_dir:str, train_dir:str, gt_dir:str, target_bones:list[str]|list[int]) -> pd.DataFrame:
    """Calculate per subject per bone metrics for predictions in pred_dir against ground truth in gt_dir, both for the TS coarse masks and the guided model's output. Returns a dataframe of metrics.
        target bones must be a list of TotalSegmentator's class names or the corresponding int labels."""
    
    if not Path(pred_dir).exists():
        raise FileNotFoundError(f"Prediction directory not found: {pred_dir}")
    
    if not Path(gt_dir).exists():
        raise FileNotFoundError(f"Ground truth directory not found: {gt_dir}")
    
    if not target_bones:
        raise ValueError("target_bones list is empty.")
    
    if not Path(train_dir).exists():
            raise FileNotFoundError(f"Training directory not found: {train_dir}")
    
    target_bones=[_total_inv[b] for b in target_bones] if isinstance(target_bones[0], str) else target_bones
    

    subjects={f.name.removesuffix(f"_{b:03d}.nii.gz") for f in Path(pred_dir).glob("*_*.nii.gz") for b in target_bones if f.name.endswith(f"_{b:03d}.nii.gz")}
    
    rows=[]
    for subject in subjects:
        for bone in target_bones:
            try:
                guided_pred= sitk.ReadImage(query_prediction(pred_dir, int(subject), bone))
                ts_pred=sitk.ReadImage(query_prediction(train_dir, int(subject), bone, ts=True))
                gt_path=Path(gt_dir) / subject / f"{TS_FISCHER_MAP[class_map['total'][bone]]}.stl"
                if not gt_path.exists():
                    warnings.warn(f"Ground truth STL not found for subject {subject}, bone {bone}: {gt_path}")
            except RuntimeError as e:
                warnings.warn(f"Couldn't read one of the images, exception: {e}")
                continue
            except FileNotFoundError as e:
                warnings.warn(f"Couldn't find at least one of the guided prediction, the totalsegmentator prediction, or the ground truth, exception: {e}")
                continue
            
            guided_metrics={}
            ts_metrics={}
            
            try:
                guided_metrics=calculate_metrics(guided_pred,gt_path)
                            
                guided_dices=guided_metrics["surface_dice"]
                guided_metrics["surface_dice_0.5mm"]=float(guided_dices[0.5])
                guided_metrics["surface_dice_1mm"]=float(guided_dices[1])
            except Exception as e:
                warnings.warn(f"Metric calculation failed for subject {subject}, bone {class_map["total"][bone]} for the guided model. Mask might be empty.")
            guided_metrics.update({"subject_id":int(subject),"bone":class_map["total"][bone],"model":"guided"})
            
            try:
                ts_metrics=calculate_metrics(ts_pred,gt_path)
                            
                ts_dices=ts_metrics["surface_dice"]
                ts_metrics["surface_dice_0.5mm"]=float(ts_dices[0.5])
                ts_metrics["surface_dice_1mm"]=float(ts_dices[1])
            
            except Exception as e:
                 warnings.warn(f"Metric calculation failed for subject {subject}, bone {class_map["total"][bone]} for totalsegmentator. Mask might be empty.")
            ts_metrics.update({"subject_id":int(subject),"bone":class_map["total"][bone],"model":"ts"})
                        
            
            rows.append(guided_metrics)
            rows.append(ts_metrics)
            
    return pd.DataFrame(rows).sort_values(["subject_id","bone","model"]).reset_index(drop=True)

def plot_metrics2(
    df: pd.DataFrame,
    out_path=None,
    bone_col: str = "bone",
    model_col: str = "model",
    subject_col: str = "subject_id",
    metrics: list[str] | None = None,
    exclude_cols: tuple = ("fold", "index"),
    sharey: bool = True,
):
    """
    Plot model comparisons for every bone and metric.

    Layout:
        Rows    = bones
        Columns = metrics
        Each panel = side-by-side boxplots for each model,
                     with individual observations overlaid.

    Parameters
    ----------
    df : pd.DataFrame
        Data containing bone, model, and metric columns.
    out_path : str or Path, optional
        Save the resulting figure.
    bone_col : str
        Column identifying the bone.
    model_col : str
        Column identifying the model.
    subject_col : str
        Subject identifier; excluded from numeric metrics.
    metrics : list[str], optional
        Explicit list of metrics to plot. Otherwise, all numeric
        columns except identifier columns are selected.
    exclude_cols : tuple
        Additional columns to exclude from metric selection.
    sharey : bool
        Use the same y-axis limits across bones for each metric.
    """

    for col in (bone_col, model_col):
        if col not in df.columns:
            raise KeyError(f"'{col}' not found in df")

    # Identify metrics
    excluded = set(exclude_cols) | {bone_col, model_col, subject_col}

    if metrics is None:
        metrics = [
            c for c in df.select_dtypes(include="number").columns
            if c not in excluded
        ]
    else:
        missing = [c for c in metrics if c not in df.columns]
        if missing:
            raise KeyError(f"Metrics not found: {missing}")

        non_numeric = [
            c for c in metrics
            if not pd.api.types.is_numeric_dtype(df[c])
        ]
        if non_numeric:
            raise TypeError(f"Non-numeric metrics: {non_numeric}")

    if not metrics:
        raise ValueError("No numeric metrics found to plot.")

    bones = df[bone_col].dropna().unique()
    models = df[model_col].dropna().unique()

    if len(bones) == 0 or len(models) == 0:
        raise ValueError("No valid bones or models found.")

    # Figure layout
    nrows = len(bones)
    ncols = len(metrics)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5 * ncols, 4 * nrows),
        squeeze=False,
        sharey="col" if sharey else False,
    )

    rng = np.random.default_rng(0)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, bone in enumerate(bones):
        bone_df = df[df[bone_col] == bone]

        for j, metric in enumerate(metrics):
            ax = axes[i, j]

            for k, model in enumerate(models):
                values = bone_df.loc[
                    bone_df[model_col] == model, metric
                ].dropna().to_numpy(float)

                if len(values) == 0:
                    continue

                x = k + 1
                color = colors[k % len(colors)]

                # Boxplot
                bp = ax.boxplot(
                    [values],
                    positions=[x],
                    widths=0.55,
                    showmeans=True,
                    showfliers=False,
                    patch_artist=True,
                )

                for box in bp["boxes"]:
                    box.set(
                        facecolor=color,
                        edgecolor=color,
                        alpha=0.2,
                    )

                for element in ("whiskers", "caps", "medians", "means"):
                    for artist in bp[element]:
                        artist.set_color(color)

                # Individual observations
                jitter = rng.uniform(-0.12, 0.12, len(values))

                ax.scatter(
                    x + jitter,
                    values,
                    s=14,
                    alpha=0.55,
                    color=color,
                    zorder=3,
                )

            ax.set_xticks(
                range(1, len(models) + 1),
                [str(m) for m in models],
                rotation=30,
                ha="right",
            )

            ax.set_title(f"{bone} — {_title(metric)}", fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            ax.set_axisbelow(True)

    fig.suptitle("Metric distributions by bone and model", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    if out_path is not None:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")

    return fig