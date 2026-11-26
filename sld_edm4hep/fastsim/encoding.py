"""Reco-track encoding for the Parnassus SLD model (v3): the three per-particle "vertex" slots of a charged reco
particle carry its impact parameters relative to the generated interaction point, not a position.

    slot vx <- asinh(d0 / S_IP) / 3        d0: signed transverse impact parameter (mm), helix extrapolated to the IP
    slot vy <- asinh(z0 / S_IP) / 3        z0: longitudinal impact parameter (mm) at that point
    slot vz <- ln(sigma_d0 / S_SIG) / 3    sigma_d0 from the track covariance (mm)

after the model's fixed per-variable standardisation (the ALEPH teacher's vx, vy, vz mean/std, kept so that the truth
side, production vertices in mm, and the event network are unchanged). The ntuple stores the pre-standardisation value
mean + std * code, so that (stored - mean) / std = code.

Why: 19 % of SLD charged tracks (89 % of them without vertex-detector hits: V0 daughters, conversions, interactions)
have |d0| of mm to ~400 mm and |z0| up to ~1.5 m. As raw positions in the teacher's units they reach 600 sigma and carry
~100 % of the squared vertex loss. asinh keeps them (they are physical) at O(3-4), the bulk (|d0| ~ 40 um) near 0.5.
Checked on SLD simulation: |helix d0| = SLD's own impact word (median ratio 1.000) and |d0|/sigma_d0 = SLD's bnorm
significance (median ratio 1.002)."""
import numpy as np

S_IP = 0.02      # mm: scale of the asinh for d0 and z0 (resolution 10-30 um, b daughters ~100-300 um)
S_SIG = 0.03     # mm: reference for ln(sigma_d0) (median sigma_d0 33 um for tracks with vertex-detector hits)
DIV = 3.0
TEACHER = {"vx": (0.206, 0.691), "vy": (0.331, 0.702), "vz": (0.34, 5.73)}   # aleph_noptcut var_transform (mean, std)


def check_config(var_transform):
    for k, (m, s) in TEACHER.items():
        got = (float(var_transform[k]["mean"]), float(var_transform[k]["std"]))
        if not np.allclose(got, (m, s)):
            raise ValueError(f"var_transform[{k}] = {got}, encoding.py assumes the teacher's {(m, s)}")


def encode_reco(d0, z0, sigma_d0):
    """mm -> stored (pre-standardisation) values for the vx, vy, vz slots; works on numpy or awkward arrays."""
    codes = (np.arcsinh(d0 / S_IP) / DIV, np.arcsinh(z0 / S_IP) / DIV, np.log(sigma_d0 / S_SIG) / DIV)
    return tuple(TEACHER[k][0] + TEACHER[k][1] * c for k, c in zip(("vx", "vy", "vz"), codes))


def decode_reco(vx, vy, vz):
    """stored values (after the inverse standardisation) -> d0, z0, sigma_d0 in mm."""
    c = [(v - TEACHER[k][0]) / TEACHER[k][1] * DIV for k, v in zip(("vx", "vy", "vz"), (vx, vy, vz))]
    return S_IP * np.sinh(c[0]), S_IP * np.sinh(c[1]), S_SIG * np.exp(c[2])


def helix_impact(rx, ry, rz, phi, omega, tan_lambda, ipx, ipy, ipz):
    """Impact parameters of a helix (LCIO track state: reference point, phi and omega there, tanLambda; B along +z)
    relative to the point (ipx, ipy, ipz). Exact circle in the transverse plane, straight line in s-z.
    d0 follows the LCIO sign convention (point of closest approach = IP + d0 * (-sin phi0, cos phi0))."""
    px, py = rx - ipx, ry - ipy
    R = 1.0 / omega
    cx, cy = px - R * np.sin(phi), py + R * np.cos(phi)
    dist = np.hypot(cx, cy)
    ar = np.abs(R)
    xx, xy = cx - ar * cx / dist, cy - ar * cy / dist                 # point on the circle closest to the IP
    sgn = np.sign(omega)
    tx, ty = -sgn * (xy - cy) / ar, sgn * (xx - cx) / ar              # direction of motion there
    phi0 = np.arctan2(ty, tx)
    d0 = -xx * np.sin(phi0) + xy * np.cos(phi0)
    dphi = np.arctan2(np.sin(phi0 - phi), np.cos(phi0 - phi))
    z0 = rz - ipz + tan_lambda * dphi / omega
    return d0, z0
