#!/usr/bin/env python3
"""
Convert per-frame MHR/SAM3D pkls -> SMPL params, then compute:
- SMPL global joint rotations (body-chain): (T, J, 3, 3)
- SMPL local joint rotations  (body-chain): (T, J, 3, 3)
- angular velocities (log map on local):    (T-1, J, 3, 3)
- angular accelerations:                    (T-2, J, 3, 3)

Additionally export NRDF-compatible 21-joint rotations by dropping SMPL joints:
  drop {0 (root/pelvis), 22, 23}  => keep 21 joints.

Usage (pixi style):
pixi run python convert_mhr_to_smpl_and_rots_nrdf.py \
  --in_dir /path/to/per_frame_pkls \
  --out_pkl /path/to/out_sequence_smpl_rots.pkl \
  --smpl_model_path /path/to/smpl_models_or_file \
  --gender neutral \
  --device cuda \
  --method pytorch \
  --single_identity 1 \
  --keep_src 1

Notes:
- Prefer providing SMPL as a folder that smplx.create can load:
    smpl_model_path/
      SMPL_NEUTRAL.pkl (or .npz depending on your setup)
      SMPL_MALE.pkl
      SMPL_FEMALE.pkl
  If your SMPL is a single .pkl file, smplx.SMPL(model_path=...) also works
  for many setups, but smplx.create tends to be more robust with folder layouts.
"""

import os
import glob
import pickle
import argparse
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path

import numpy as np
import torch
import smplx
from scipy.spatial.transform import Rotation as SciR
from tqdm import tqdm
import pdb

from mhr.mhr import MHR
from conversion import Conversion


# -----------------------------
# IO helpers
# -----------------------------
def load_pkl(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)

def save_pkl(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def natural_key(s: str) -> List[Any]:
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(s))]

def as_tensor(x, device: str, dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.tensor(x, device=device, dtype=dtype)

def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


# -----------------------------
# Build MHR parameter dict (from your SAM3D per-frame dumps)
# -----------------------------
# ---- instead of build_mhr_parameters_from_frames(...) ----
def build_mhr_vertices_from_frames(frames_src, device: str, key="pred_vertices", meters_to_cm=True):
    verts = []
    for fr in frames_src:
        if key not in fr:
            raise KeyError(f"Missing '{key}' in frame dict. Available keys: {list(fr.keys())}")
        v = np.asarray(fr[key], dtype=np.float32)  # (V,3)
        if v.ndim != 2 or v.shape[1] != 3:
            raise ValueError(f"{key} must be (V,3), got {v.shape}")
        if meters_to_cm:
            # SAM3D-body chooses meter for body to be consistent with other object results from SAM3D; 
            # while the conversion tool is in consistent with MHR model, which uses centimeter for vertices unit.
            v = v * 100.0
        verts.append(torch.from_numpy(v))
    verts = torch.stack(verts, dim=0).to(device=device, dtype=torch.float32)  # (T,V,3)
    return verts

# def build_mhr_parameters_from_frames(frame_dicts: List[Dict[str, Any]], device: str) -> Dict[str, torch.Tensor]:
#     global_orient, body_pose, hand_pose, betas = [], [], [], []
#     expression, scale, cam_t = [], [], []

#     pdb.set_trace()
#     for fr in frame_dicts:
#         if "global_rot" not in fr:
#             raise KeyError("Missing 'global_rot' in a frame dict.")
#         if "body_pose_params" not in fr:
#             raise KeyError("Missing 'body_pose_params' in a frame dict.")
#         if "shape_params" not in fr:
#             raise KeyError("Missing 'shape_params' in a frame dict.")

#         global_orient.append(np.asarray(fr["global_rot"], dtype=np.float32).reshape(3,))
#         body_pose.append(np.asarray(fr["body_pose_params"], dtype=np.float32).reshape(-1,))
#         betas.append(np.asarray(fr["shape_params"], dtype=np.float32).reshape(-1,))

#         hand_pose.append(np.asarray(fr["hand_pose_params"], dtype=np.float32).reshape(-1,)
#                          if ("hand_pose_params" in fr and fr["hand_pose_params"] is not None) else None)

#         expression.append(np.asarray(fr["expr_params"], dtype=np.float32).reshape(-1,)
#                           if ("expr_params" in fr and fr["expr_params"] is not None) else None)

#         scale.append(np.asarray(fr["scale_params"], dtype=np.float32).reshape(-1,)
#                      if ("scale_params" in fr and fr["scale_params"] is not None) else None)

#         cam_t.append(np.asarray(fr["pred_cam_t"], dtype=np.float32).reshape(3,)
#                      if ("pred_cam_t" in fr and fr["pred_cam_t"] is not None) else None)

#     B = len(frame_dicts)
#     global_orient = np.stack(global_orient, axis=0)
#     body_pose = np.stack(body_pose, axis=0)
#     betas = np.stack(betas, axis=0)

#     def pack_optional(list_of_vecs):
#         if not any(v is not None for v in list_of_vecs):
#             return None
#         D = max(v.shape[0] for v in list_of_vecs if v is not None)
#         out = np.zeros((B, D), dtype=np.float32)
#         for i, v in enumerate(list_of_vecs):
#             if v is None:
#                 continue
#             out[i, :v.shape[0]] = v
#         return out

#     hand_pose_arr = pack_optional(hand_pose)
#     expr_arr = pack_optional(expression)
#     scale_arr = pack_optional(scale)

#     cam_t_arr = None
#     if any(v is not None for v in cam_t):
#         cam_t_arr = np.zeros((B, 3), dtype=np.float32)
#         for i, v in enumerate(cam_t):
#             if v is None:
#                 continue
#             cam_t_arr[i] = v

#     # (Pdb) len(conversion_results.result_parameters)
#     # 3
#     # (Pdb) conversion_results.result_parameters.keys()
#     # dict_keys(['lbs_model_params', 'identity_coeffs', 'face_expr_coeffs'])
#     # (Pdb) conversion_results.result_parameters['lbs_model_params'].shape
#     # torch.Size([8, 204])
#     # (Pdb) conversion_results.result_parameters['identity_coeffs'].shape
#     # torch.Size([8, 45])
#     # (Pdb) conversion_results.result_parameters['face_expr_coeffs'].shape
#     # torch.Size([8, 72])

#     # Provide multiple key aliases (converter may check specific names)
#     mhr_params: Dict[str, torch.Tensor] = {}

#     mhr_params["global_orient"] = as_tensor(global_orient, device)
#     mhr_params["global_rot"] = as_tensor(global_orient, device)
#     mhr_params["root_orient"] = as_tensor(global_orient, device)

#     mhr_params["body_pose"] = as_tensor(body_pose, device)
#     mhr_params["pose_body"] = as_tensor(body_pose, device)
#     mhr_params["body_pose_params"] = as_tensor(body_pose, device)

#     mhr_params["betas"] = as_tensor(betas, device)
#     mhr_params["shape"] = as_tensor(betas, device)
#     mhr_params["shape_params"] = as_tensor(betas, device)

#     # These are optional and may be unused by MHR->SMPL conversion
#     if hand_pose_arr is not None:
#         mhr_params["hand_pose"] = as_tensor(hand_pose_arr, device)
#         mhr_params["hand_pose_params"] = as_tensor(hand_pose_arr, device)

#     if expr_arr is not None:
#         mhr_params["expression"] = as_tensor(expr_arr, device)
#         mhr_params["expr"] = as_tensor(expr_arr, device)
#         mhr_params["expr_params"] = as_tensor(expr_arr, device)

#     if scale_arr is not None:
#         mhr_params["scale"] = as_tensor(scale_arr, device)
#         mhr_params["scale_params"] = as_tensor(scale_arr, device)

#     if cam_t_arr is not None:
#         mhr_params["cam_t"] = as_tensor(cam_t_arr, device)
#         mhr_params["pred_cam_t"] = as_tensor(cam_t_arr, device)

#     return mhr_params


# -----------------------------
# Rotation math utils
# -----------------------------
def axis_angle_to_rotmat_batch(aa: np.ndarray) -> np.ndarray:
    """
    aa: (T, J, 3) or (N, 3)
    return: (T, J, 3, 3) or (N, 3, 3)
    """
    aa = np.asarray(aa, dtype=np.float64)
    if aa.ndim == 2:
        return SciR.from_rotvec(aa).as_matrix().astype(np.float32)
    if aa.ndim == 3:
        T, J, _ = aa.shape
        mats = SciR.from_rotvec(aa.reshape(-1, 3)).as_matrix()
        return mats.reshape(T, J, 3, 3).astype(np.float32)
    raise ValueError(f"Unexpected aa shape: {aa.shape}")

def global_to_local_rotations(global_R: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """
    global_R: (T, J, 3, 3)
    parents: (J,) with -1 for root
    local_R: (T, J, 3, 3) where local_R[root] = global_R[root]
             and local_R[j] = global_R[parent]^T * global_R[j]
    """
    T, J = global_R.shape[:2]
    local_R = np.zeros_like(global_R)
    for j in range(J):
        p = int(parents[j])
        if p < 0 or p == j:
            local_R[:, j] = global_R[:, j]
        else:
            Rp = np.transpose(global_R[:, p], (0, 2, 1))
            local_R[:, j] = Rp @ global_R[:, j]
    return local_R

def matrix_log_map(Rm: np.ndarray) -> np.ndarray:
    """
    Rm: (3,3) rotation matrix
    returns skew (3,3) in so(3) corresponding to log(Rm)
    """
    U, _, Vt = np.linalg.svd(Rm)
    Rproj = U @ Vt
    rotvec = SciR.from_matrix(Rproj).as_rotvec()
    wx, wy, wz = rotvec
    return np.array([[0, -wz, wy],
                     [wz, 0, -wx],
                     [-wy, wx, 0]], dtype=np.float32)

def compute_angular_velocities(local_R: np.ndarray) -> np.ndarray:
    """
    local_R: (T, J, 3, 3)
    omega:   (T-1, J, 3, 3) where omega[t,j] = log( R(t)^T R(t+1) )
    """
    T, J = local_R.shape[:2]
    out = np.zeros((T - 1, J, 3, 3), dtype=np.float32)
    for t in tqdm(range(T - 1), desc="omega (log map)"):
        Rt = local_R[t]
        Rt1 = local_R[t + 1]
        for j in range(J):
            dR = Rt[j].T @ Rt1[j]
            out[t, j] = matrix_log_map(dR)
    return out

def compute_angular_accelerations(omega: np.ndarray) -> np.ndarray:
    """
    omega: (T-1, J, 3, 3)
    alpha: (T-2, J, 3, 3)
    """
    return omega[1:] - omega[:-1]


# -----------------------------
# SMPL parents + axis-angle extraction (body chain)
# -----------------------------
def get_model_parents(model) -> np.ndarray:
    if hasattr(model, "parents"):
        return to_numpy(model.parents).astype(np.int32)
    raise AttributeError("Could not find model.parents; check your smplx version/model.")

def extract_axis_angles_from_smpl_params(smpl_params: Dict[str, Any], B: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      global_orient_aa: (B, 3)
      body_pose_aa:     (B, K, 3)   (K = body_pose_dim/3)
    """
    def pick(*keys):
        for k in keys:
            if k in smpl_params and smpl_params[k] is not None:
                return to_numpy(smpl_params[k])
        return None

    global_orient = pick("global_orient", "root_orient", "global_rot")
    body_pose = pick("body_pose", "pose_body", "body_pose_params")

    if global_orient is None or body_pose is None:
        raise KeyError(f"Missing required SMPL keys. Found keys: {list(smpl_params.keys())}")

    global_orient = np.asarray(global_orient, dtype=np.float32).reshape(B, 3)
    body_pose = np.asarray(body_pose, dtype=np.float32).reshape(B, -1)
    K = body_pose.shape[1] // 3
    if K * 3 != body_pose.shape[1]:
        raise ValueError(f"body_pose dim not divisible by 3: {body_pose.shape}")
    body_pose = body_pose.reshape(B, K, 3)
    return global_orient, body_pose

def smpl_params_to_aa24(smpl_params: Dict[str, Any]) -> np.ndarray:
    """
    Returns axis-angle pose for SMPL 24 joints:
      aa24: (T,24,3)  where [0]=root(global_orient), [1:]=body_pose joints
    """
    go = to_numpy(smpl_params["global_orient"]).astype(np.float32).reshape(-1, 3)   # (T,3)
    bp = to_numpy(smpl_params["body_pose"]).astype(np.float32).reshape(-1, 69)     # (T,69)
    T = go.shape[0]
    bp = bp.reshape(T, 23, 3)
    aa24 = np.concatenate([go[:, None, :], bp], axis=1)  # (T,24,3)
    return aa24

def compute_body_chain_global_rots(model, params: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes global rotations for the kinematic chain defined by:
      root + body_pose joints
    Returns:
      global_R: (B, J, 3, 3) where J = 1 + K
      parents:  (J,)
    """
    B = None
    for v in params.values():
        if isinstance(v, torch.Tensor) and v.ndim >= 1:
            B = int(v.shape[0]); break
        if isinstance(v, np.ndarray) and v.ndim >= 1:
            B = int(v.shape[0]); break
    if B is None:
        raise ValueError("Could not infer batch size from params.")

    parents_full = get_model_parents(model)
    global_orient_aa, body_pose_aa = extract_axis_angles_from_smpl_params(params, B)

    R_root = axis_angle_to_rotmat_batch(global_orient_aa.reshape(B, 1, 3))[:, 0]  # (B,3,3)
    R_body = axis_angle_to_rotmat_batch(body_pose_aa)                              # (B,K,3,3)

    K = R_body.shape[1]
    J = 1 + K
    parents = parents_full[:J].astype(np.int32)

    global_R = np.zeros((B, J, 3, 3), dtype=np.float32)
    global_R[:, 0] = R_root
    for j in range(1, J):
        p = int(parents[j])
        if p < 0:
            global_R[:, j] = np.eye(3, dtype=np.float32)[None]
        else:
            global_R[:, j] = global_R[:, p] @ R_body[:, j - 1]
    return global_R, parents


# -----------------------------
# NRDF joint subsetting (drop 0,22,23 from SMPL 24 joints)
# -----------------------------
def nrdf_select_21_from_smpl24(global_rots_24: np.ndarray,
                               local_rots_24: np.ndarray,
                               omega_24: np.ndarray,
                               alpha_24: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Inputs are assumed (T,24,3,3), (T,24,3,3), (T-1,24,3,3), (T-2,24,3,3)
    Drops joints [0,22,23] and keeps the remaining 21 joints.

    NOTE:
    - This is purely an index subset; it does not "re-parent" the chain.
    - Many NRDF pipelines treat joints independently (as SO(3)^21 elements),
      so this is typically fine. If you need a re-parented kinematic tree,
      also export a 21-joint parents array and recompute locals accordingly.
    """
    drop = {0, 22, 23}
    keep = [i for i in range(24) if i not in drop]
    if len(keep) != 21:
        raise RuntimeError(f"Expected 21 kept joints, got {len(keep)} with keep={keep}")
    keep = np.array(keep, dtype=np.int64)

    return {
        "nrdf_keep_indices": keep,
        "nrdf_global_rots_21": global_rots_24[:, keep],
        "nrdf_local_rots_21":  local_rots_24[:, keep],
        "nrdf_omega_21":       omega_24[:, keep],
        "nrdf_alpha_21":       alpha_24[:, keep],
    }


def build_transl_from_frames(frames_src, device: torch.device,
                             key="pred_cam_t",
                             meters_to_cm=False,
                             flip_x=False):
    """
    Build a (T,3) translation array from SAM3D/MHR frame dicts.

    - key="pred_cam_t" is SAM3D's camera translation.
    - meters_to_cm: scale by 100 to match the cm convention used by the conversion tool.
    - flip_x: optional to replicate your earlier visualization trick (cam_t[0] *= -1).
    """
    ts = []
    for fr in frames_src:
        if key not in fr or fr[key] is None:
            raise KeyError(f"Missing '{key}' in frame dict. Available keys: {list(fr.keys())}")
        t = np.asarray(fr[key], dtype=np.float32).reshape(3,)
        if flip_x:
            t[0] *= -1.0
        if meters_to_cm:
            t = t * 100.0
        ts.append(torch.from_numpy(t))
    transl = torch.stack(ts, dim=0).to(device=device, dtype=torch.float32)  # (T,3)
    return transl

def build_focal_length_from_frames(frames_src,
                                  key="focal_length",
                                  device: torch.device = torch.device("cpu")):
    """
    Returns:
      focal: torch.FloatTensor (T,)  (pixels)
    Accepts per-frame:
      - scalar
      - shape (1,)
      - shape (2,) (fx, fy)  -> we store mean (fx+fy)/2
    """
    focals = []
    for fr in frames_src:
        if key not in fr or fr[key] is None:
            raise KeyError(f"Missing '{key}' in frame dict. Available keys: {list(fr.keys())}")
        f = np.asarray(fr[key], dtype=np.float32).reshape(-1)
        if f.size == 1:
            fv = float(f[0])
        elif f.size == 2:
            fv = float(0.5 * (f[0] + f[1]))
        else:
            raise ValueError(f"Unexpected focal_length shape/value: {fr[key]} -> {f.shape}")
        focals.append(fv)
    focal = torch.tensor(focals, device=device, dtype=torch.float32)  # (T,)
    return focal

def nrdf_drop_to_21_from_aa24(aa24: np.ndarray) -> Dict[str, np.ndarray]:
    """
    aa24: (T,24,3)
    returns:
      aa21: (T,21,3) and flat (T,63)
    """
    drop = {0, 22, 23}
    keep = [i for i in range(24) if i not in drop]  # length 21
    keep = np.array(keep, dtype=np.int64)
    aa21 = aa24[:, keep, :]
    return {
        "nrdf_keep_indices": keep,
        "nrdf_pose_aa_21": aa21,
        "nrdf_pose_aa_63": aa21.reshape(aa21.shape[0], -1),
    }


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=str, required=True)
    ap.add_argument("--out_pkl", type=str, required=True)

    ap.add_argument("--smpl_model_path", type=str, required=True,
                    help="Path to SMPL model folder (preferred for smplx.create) or a single SMPL .pkl.")
    ap.add_argument("--gender", type=str, default="neutral", choices=["neutral", "male", "female"])

    ap.add_argument("--device", type=str, default="cpu", choices=["cuda", "cpu"])
    ap.add_argument("--method", type=str, default="pytorch", choices=["pytorch", "pymomentum"])
    ap.add_argument("--lod", type=int, default=1)
    ap.add_argument("--single_identity", type=int, default=1)

    ap.add_argument("--keep_src", type=int, default=1)
    ap.add_argument("--return_errors", type=int, default=1)

    args = ap.parse_args()
    # device = args.device
    # after args = ap.parse_args()
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "You passed --device cuda but torch.cuda.is_available() is False. "
                "Your pixi env likely has CPU-only PyTorch, or CUDA isn't visible."
            )
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    print("using device :", device)

    # 1) Load per-frame pkls
    pkl_files = sorted(glob.glob(os.path.join(args.in_dir, "*.pkl")), key=natural_key)
    # pkl_files = pkl_files[:5] # for testing only
    if not pkl_files:
        raise FileNotFoundError(f"No .pkl files found in {args.in_dir}")

    frames_src: List[Dict[str, Any]] = []
    not_loaded = 0
    for p in pkl_files:
        obj = load_pkl(p)
        if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
            fr = obj[0]
        elif isinstance(obj, dict):
            fr = obj
        else:
            print(f"Passed {p}")
            not_loaded += 1
            continue
            # pdb.set_trace()
            # raise ValueError(f"Unexpected pkl content type in {p}: {type(obj)}")
        fr["_src_path"] = p
        frames_src.append(fr)
    print("MHR keys in first frame:", list(frames_src[0].keys()))

    T = len(frames_src)
    # T = len(frames_src) - not_loaded
    print(f"Loaded {T} frames from: {args.in_dir}")

    # 2) Init MHR + SMPL + converter
    print("Initializing MHR...")
    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mhr_model = MHR.from_files(lod=1, folder=Path("/home/nan/Desktop/MHR/assets"), device=device)
    # print("using device :", device)

    print("Initializing SMPL...")
    # Prefer smplx.create; it handles folder-based models more consistently.
    # If args.smpl_model_path is a file (e.g., .pkl), smplx.create may or may not work depending on smplx version.
    # In that case, you can switch to smplx.SMPL(model_path=...) below.
    try:
        smpl_model = smplx.create(
            model_path=args.smpl_model_path,
            model_type="smpl",
            gender=args.gender,
            num_betas=10,
            batch_size=T,
        ).to(device)
    except Exception as e:
        print("[WARN] smplx.create(model_type='smpl') failed, falling back to smplx.SMPL(model_path=...).")
        print("       Error was:", repr(e))
        smpl_model = smplx.SMPL(
            model_path=args.smpl_model_path,
            gender=args.gender,
            num_betas=10,
            batch_size=T,
        ).to(device)

    print("Creating converter...")
    converter = Conversion(mhr_model=mhr_model, smpl_model=smpl_model, method=args.method)

    # # 3) Build mhr_parameters (batched)
    # mhr_params = build_mhr_parameters_from_frames(frames_src, device=device)

    # # 4) Convert MHR -> SMPL params
    # print("Converting MHR → SMPL parameters...")
    # results = converter.convert_mhr2smpl(
    #     mhr_parameters=mhr_params,
    #     single_identity=bool(args.single_identity),
    #     return_smpl_parameters=True,
    #     return_smpl_vertices=False,
    #     return_fitting_errors=bool(args.return_errors),
    #     return_smpl_meshes=False,
    # )

    # 3) Build vertices (batched)
    mhr_vertices = build_mhr_vertices_from_frames(frames_src, device=device, key="pred_vertices", meters_to_cm=True)

    # 3b) Build translation (batched) from SAM3D pred_cam_t
    mhr_transl = build_transl_from_frames(
        frames_src,
        device=device,
        key="pred_cam_t",
        meters_to_cm=False,
        flip_x=False,   # set True only if you really want that old visualization convention
    )

    # 3c) Build focal length (batched) from SAM3D
    mhr_focal = build_focal_length_from_frames(
        frames_src,
        key="focal_length",
        device=device,
    )

    # 4) Convert MHR(vertices) -> SMPL params
    print("Converting MHR vertices → SMPL parameters...")
    results = converter.convert_mhr2smpl(
        mhr_vertices=mhr_vertices,        # <-- use vertices
        mhr_parameters=None,              # <-- no params
        single_identity=bool(args.single_identity),
        return_smpl_parameters=True,
        return_smpl_vertices=False,
        return_fitting_errors=bool(args.return_errors),
        return_smpl_meshes=False,
    )


    smpl_params = getattr(results, "result_parameters", None)
    if not isinstance(smpl_params, dict):
        raise RuntimeError("Converter did not return a parameter dict as result_parameters.")

    # before overriding:
    transl_fit = smpl_params.get("transl", None)
    smpl_params["transl_fit"] = transl_fit if transl_fit is not None else None
    smpl_params["transl"] = mhr_transl

    # NEW: keep focal length (per-frame)
    smpl_params["focal_length"] = mhr_focal

    # extract aa rotations
    smpl_aa24 = smpl_params_to_aa24(smpl_params)  # (T,24,3)
    # pdb.set_trace()

    errors = getattr(results, "result_errors", None) if args.return_errors else None

    # 5) Compute SMPL body-chain global & local rotations
    print("Computing SMPL body-chain global rotation matrices (FK on rotation chain)...")
    smpl_global_rots, smpl_parents = compute_body_chain_global_rots(
        model=smpl_model,
        params=smpl_params,
    )
    print(f"SMPL body-chain global rots: {smpl_global_rots.shape} (T, J, 3, 3)")
    print(f"SMPL body-chain parents:     {smpl_parents.shape} (J,)")

    print("Computing SMPL body-chain local rotations...")
    smpl_local_rots = global_to_local_rotations(smpl_global_rots, smpl_parents)
    print(f"SMPL body-chain local rots:  {smpl_local_rots.shape} (T, J, 3, 3)")

    print("Computing SMPL angular velocities/accelerations...")
    smpl_omega = compute_angular_velocities(smpl_local_rots)      # (T-1,J,3,3)
    smpl_alpha = compute_angular_accelerations(smpl_omega)        # (T-2,J,3,3)

    # 6) NRDF export: requires SMPL 24 joints, drop [0,22,23]
    nrdf_pack = None
    if smpl_global_rots.shape[1] == 24:
        nrdf_pack = nrdf_select_21_from_smpl24(
            global_rots_24=smpl_global_rots,
            local_rots_24=smpl_local_rots,
            omega_24=smpl_omega,
            alpha_24=smpl_alpha,
        )
        print("NRDF 21-joint export enabled (dropped joints 0,22,23).")
    else:
        print(f"[WARN] Body-chain joint count is {smpl_global_rots.shape[1]}, not 24.")
        print("       Skipping NRDF (drop 0,22,23) export because indexing would be ambiguous.")

    # 7) Pack and save (per-frame + batched backup)
    def slice_param_dict(d: Dict[str, Any], i: int) -> Dict[str, Any]:
        sliced = {}
        for k, v in d.items():
            if isinstance(v, torch.Tensor):
                vv = v.detach().cpu()
                sliced[k] = vv[i].numpy() if (vv.ndim >= 1 and vv.shape[0] == T) else vv.numpy()
            else:
                vv = np.asarray(v)
                sliced[k] = vv[i] if (vv.ndim >= 1 and vv.shape[0] == T) else vv
        return sliced

    out_frames = []
    for i in range(T):
        item = {}
        if args.keep_src:
            item["src"] = frames_src[i]
        item["smpl_params"] = slice_param_dict(smpl_params, i)
        if errors is not None:
            err_np = to_numpy(errors)
            item["fit_error"] = float(err_np[i]) if (err_np.ndim >= 1 and err_np.shape[0] == T) else err_np
        out_frames.append(item)

    batched_smpl_params = {k: to_numpy(v) for k, v in smpl_params.items()}
    focal_np = to_numpy(mhr_focal)

    out_obj: Dict[str, Any] = {
        "meta": {
            "in_dir": args.in_dir,
            "n_frames": T,
            "target_model": "smpl",
            "smpl_model_path": args.smpl_model_path,
            "gender": args.gender,
            "num_betas": int(getattr(smpl_model, "num_betas", 10)),
            "method": args.method,
            "lod": args.lod,
            "single_identity": bool(args.single_identity),
        },

        # # per-frame convenience
        # "frames": out_frames,
        
        # NEW: convenient top-level focal for render scripts
        "focal_length": focal_np,  # (T,)
        
        # batched SMPL parameters (backup reference)
        "smpl_parameters": batched_smpl_params,

        # body-chain rotations and derivatives
        "smpl_joint_parents": smpl_parents,                 # (J,)
        "smpl_global_rots": smpl_global_rots,               # (T,J,3,3)
        "smpl_local_rots": smpl_local_rots,                 # (T,J,3,3)
        "smpl_angular_velocities": smpl_omega,              # (T-1,J,3,3)
        "smpl_angular_accelerations": smpl_alpha,           # (T-2,J,3,3)

        # optional errors
        "fit_errors": to_numpy(errors) if errors is not None else None,
    }

    out_obj["smpl_axis_angle_24"] = smpl_aa24                # (T,24,3)
    out_obj["smpl_axis_angle_24_flat"] = smpl_aa24.reshape(T, -1)  # (T,72)

    if nrdf_pack is not None:
        out_obj["nrdf"] = nrdf_pack

    if smpl_aa24.shape[1] == 24:
        out_obj["nrdf_aa"] = nrdf_drop_to_21_from_aa24(smpl_aa24)

    save_pkl(out_obj, args.out_pkl)
    print(f"Saved to: {args.out_pkl}")

    print("\nSummary:")
    print("  smpl_global_rots:", out_obj["smpl_global_rots"].shape)
    print("  smpl_local_rots: ", out_obj["smpl_local_rots"].shape)
    print("  omega:           ", out_obj["smpl_angular_velocities"].shape)
    print("  alpha:           ", out_obj["smpl_angular_accelerations"].shape)
    if "nrdf" in out_obj:
        print("  nrdf_global_rots_21:", out_obj["nrdf"]["nrdf_global_rots_21"].shape)
        print("  nrdf_local_rots_21: ", out_obj["nrdf"]["nrdf_local_rots_21"].shape)
    if "nrdf_aa" in out_obj:
        print("  nrdf_pose_aa_21:    ", out_obj["nrdf_aa"]["nrdf_pose_aa_21"].shape)
        print("  nrdf_pose_aa_63:    ", out_obj["nrdf_aa"]["nrdf_pose_aa_63"].shape)



if __name__ == "__main__":
    main()


# Example:
# pixi run python convert_mhr_to_smpl_and_rots_nrdf.py \
#   --in_dir /home/nan/Desktop/NRMFOptim/sprintMesh2/pkl_files \
#   --out_pkl /home/nan/Desktop/NRMFOptim/sprintMesh2/out_sequence_smpl_rots.pkl \
#   --smpl_model_path /home/nan/Desktop/NRMFOptim/smplhub/smpl/SMPL_N_model_generate_from_npz.pkl \
#   --gender neutral \
#   --method pytorch \
#   --single_identity 1 \
#   --keep_src 1

# pixi run python convert_mhr_to_smpl_and_rots_nrdf.py   --in_dir /home/nan/Desktop/NRMFOptim/sprintMesh2/pkl_files   --out_pkl /home/nan/Desktop/NRMFOptim/sprintMesh2/out_sequence_smpl_rots.pkl   --smpl_model_path /home/nan/Desktop/NRMFOptim/smplhub/smpl/SMPL_N_model_generate_from_npz.pkl   --gender neutral      --method pytorch   --single_identity 1   --keep_src 1


