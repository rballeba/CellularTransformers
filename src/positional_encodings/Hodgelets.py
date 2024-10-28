import numpy as np
import torch
from jaxtyping import Float
from scipy.linalg import svdvals
from sklearn.linear_model import (
    OrthogonalMatchingPursuitCV,
    OrthogonalMatchingPursuit,
    Lasso,
)
from toponetx.classes import CellComplex, SimplicialComplex

from MathUtils import IHT, gram_matrix
from datasets.cv.brep.CellComplexBRep import CellComplexBRep
from positional_encodings.BasePositionalEncodings import BasePositionalEncodings
from positional_encodings.SignalProcessing import pad_atoms_if_needed
from positional_encodings.TopologicalSlepians import (
    compute_hodge_laplacian,
    sort_rows,
    compute_b1b2_boundary_matrices,
)


def hann_gen(R, M, gamma):
    # helper function
    # returns a Hann window function
    def hann(x):
        x = x * (x < 0) * (x > (-R * gamma / (M + 1 - R)))
        return 0.5 + 0.5 * np.cos(2 * np.pi * (0.5 + x * (M + 1 - R) / (R * gamma)))

    return hann


def shifted_scaled_hann_gen(R, M, m, scale=lambda x: x, gamma=1.0):
    # helper function
    # returns a shifted and scaled Hann window function
    hann = hann_gen(R, M, gamma)

    def shifted_hann(x):
        return hann(scale(x) - m * gamma / (M + 1 - R))

    return shifted_hann


def log_shifted_hann_gen(R, M, m, gamma=1.0, eps=1e-8):
    # helper function
    # returns a shifted and log-scaled Hann window function
    # hann = hann_gen(R, M, gamma)
    # def shifted_hann(x):
    #     return hann(np.log(x+eps) - m*gamma/(M+1-R))
    # return shifted_hann
    return shifted_scaled_hann_gen(R, M, m, lambda x: np.log(x + eps), gamma)


def log_wavelet_kernels_gen(R, M, gamma, eps=1e-8):
    # returns a scaling kernel and a list of wavelet kernels
    kernels = [log_shifted_hann_gen(R, M, m + 2, gamma) for m in range(M - 1)]

    scale = lambda x: np.sqrt(
        3 * R / 8 - np.sum(np.array([y(x) ** 2 for y in kernels]), axis=0) + eps
    )

    return scale, kernels


def create_atoms(L, kernels):
    w, v = np.linalg.eigh(L)
    atoms = np.array([v @ np.diag(k(w)) @ v.T for k in kernels]).transpose([2, 0, 1])
    return atoms


def lifted_atoms(bd, scale, kernels, eps=1e-8):
    L = bd.T @ bd
    L_lifted = bd @ bd.T

    w, v = np.linalg.eigh(L)
    w_lifted, v_lifted = np.linalg.eigh(L_lifted)
    w_thresh = w_lifted.copy()
    w_thresh[np.where(w_thresh < eps)] = 1

    scaling = np.array([v @ np.diag(scale(w)) @ v.T]).transpose([2, 0, 1])
    wavelets = np.array(
        [
            bd.T @ v_lifted @ np.diag(k(w_lifted) / w_thresh) @ v_lifted.T
            for k in kernels
        ]
    ).transpose([2, 0, 1])

    return scaling, wavelets


class Hodgelet:

    def __init__(self, B1, B2, dim, cc: CellComplex):

        # build Hodge Laplacian matrices
        self.B1 = self.B2 = self.L_lower = self.L_upper = self.L = None

        self.lower = dim > 0
        self.upper = dim < cc.dim

        self.N0 = cc.shape[0]
        self.number_of_atoms = {0: self.N0}
        if cc.dim > 0:
            self.N1 = cc.shape[1]
            self.number_of_atoms[1] = self.N1
        if cc.dim > 1:
            self.N2 = cc.shape[2]
            self.number_of_atoms[2] = self.N2

        self.dim = dim
        self.B1 = B1
        self.B2 = B2

        self.L, self.L_upper, self.L_lower = compute_hodge_laplacian(
            self.B1, self.B2, dim
        )

        # default set of atoms: identity matrix
        # each *column* is a dictionary atom
        self.atoms_flat = np.eye(self.number_of_atoms[dim])

    def __str__(self):
        return f"Generic Hodgelet class:\nN0={self.N0}\nN1={self.N1}\nN2={self.N2}"

    def frame(self):
        s = svdvals(self.atoms_flat)
        return s[-1] ** 2, s[0] ** 2

    def babel(self, ks):
        G = sort_rows(gram_matrix(self.atoms_flat))
        return [np.max(np.sum(G[:, 1 : k + 1], axis=1)) for k in ks]

    def omp(self, x, cv=False, k=None, err=None):
        if cv:
            reg = OrthogonalMatchingPursuitCV(fit_intercept=False).fit(
                self.atoms_flat, x
            )
        else:

            reg = OrthogonalMatchingPursuit(
                tol=err, n_nonzero_coefs=k, fit_intercept=False
            ).fit(self.atoms_flat, x)
        return reg

    def lasso_(self, x, alpha_lasso=None, max_iter_lasso=20000):
        reg = Lasso(alpha=alpha_lasso, max_iter=max_iter_lasso).fit(self.atoms_flat, x)
        return reg

    def iht(self, x, M, thresh=1e-15):
        m = self.atoms_flat.shape[1]
        reg = IHT(x, self.atoms_flat, np.linalg.pinv(self.atoms_flat), m, M, thresh)
        return reg

    def flat_transform(self, x):
        return np.einsum("ji,j...->i...", self.atoms_flat, x)

    def uft(self, x, sg_sq, x_oracle=None):
        W = self.atoms_flat.T
        Wp = np.linalg.pinv(W)

        if x_oracle is not None:
            mu = W @ x_oracle
        else:
            mu = W @ x

        A = np.linalg.norm(np.outer(mu, mu) * (Wp.T @ Wp), 1, axis=1)
        B = sg_sq * np.linalg.norm((Wp.T @ Wp) * (W @ W.T), 1, axis=1)
        T = (B < A).astype(int)

        return Wp @ np.diag(T) @ W @ x


class FourierBasis(Hodgelet):

    def __init__(self, B1, B2, dim, cc: CellComplex):
        super().__init__(B1, B2, dim, cc)

        _, self.atoms_flat = np.linalg.eigh(self.L)
        self.atoms_flat = np.asarray(self.atoms_flat)

    def __str__(self):
        return f"Fourier Basis class:\nN0={self.N0}\nN1={self.N1}\nN2={self.N2}"


class JointHodgelet(Hodgelet):

    def __init__(self, B1, B2, dim, cc, scale, kernels):
        super().__init__(B1, B2, dim, cc)

        w, v = np.linalg.eigh(self.L)

        self.scale = scale
        self.kernels = kernels

        # N_dim x M x N_dim
        self.atoms = np.array(
            [v @ np.diag(k(w)) @ v.T for k in [self.scale] + self.kernels]
        ).transpose([2, 0, 1])
        # N_dim x M*N_dim
        self.atoms_flat = self.atoms.reshape(-1, self.number_of_atoms[dim]).T

    def __str__(self):
        return f"Joint Hodgelet class:\nN0={self.N0}\nN1={self.N1}\nN2={self.N2}"

    def transform(self, x):
        return np.einsum("ijk,k...->ij...", self.atoms, x)


class SeparateHodgelet(Hodgelet):

    def __init__(self, B1, B2, dim, cc, scale1, kernels1, scale2, kernels2):
        super().__init__(B1, B2, dim, cc)

        self.scale1 = self.kernels1 = None
        self.scale2 = self.kernels2 = None
        self.atoms1 = self.atoms2 = None

        if self.lower:
            self.scale1 = scale1
            self.kernels1 = kernels1
            self.atoms1 = create_atoms(self.L_lower, [self.scale1] + self.kernels1)
            atoms1_flat = self.atoms1.reshape(-1, self.number_of_atoms[dim]).T

        if self.upper:
            self.scale2 = scale2
            self.kernels2 = kernels2
            self.atoms2 = create_atoms(self.L_upper, [self.scale2] + self.kernels2)
            atoms2_flat = self.atoms2.reshape(-1, self.number_of_atoms[dim]).T

        if not self.lower:
            self.atoms_flat = atoms2_flat
        elif not self.upper:
            self.atoms_flat = atoms1_flat
        else:
            self.atoms_flat = np.hstack([atoms1_flat, atoms2_flat])

    def __str__(self):
        return f"Separate Hodgelet class:\nN0={self.N0}\nN1={self.N1}\nN2={self.N2}"

    def transform(self, x):
        y1 = y2 = None
        if self.lower:
            y1 = np.einsum("ijk,k...->ij...", self.atoms1, x)
        if self.upper:
            y2 = np.einsum("ijk,k...->ij...", self.atoms2, x)

        return y1, y2


def get_hodgelets(
    c_complex: CellComplex | SimplicialComplex,
    dim_to_compute_slepians: int,
    R=3,
    M=4,
):
    B1, B2 = compute_b1b2_boundary_matrices(c_complex)
    L, L_upper, L_lower = compute_hodge_laplacian(B1, B2, dim_to_compute_slepians)
    w = np.linalg.eigvalsh(L)
    if dim_to_compute_slepians < c_complex.dim:
        w_upper = np.linalg.eigvalsh(L_upper)
        scale_upper, kernel_upper = log_wavelet_kernels_gen(
            R, M, np.log(np.max(w_upper))
        )
    else:
        scale_upper, kernel_upper = None, None

    if dim_to_compute_slepians > 0:
        w_lower = np.linalg.eigvalsh(L_lower)
        scale_lower, kernel_lower = log_wavelet_kernels_gen(
            R, M, np.log(np.max(w_lower))
        )
    else:
        scale_lower, kernel_lower = None, None
    W_joint = JointHodgelet(
        B1,
        B2,
        dim_to_compute_slepians,
        c_complex,
        *log_wavelet_kernels_gen(R, M, np.log(np.max(w))),
    )
    W_sep = SeparateHodgelet(
        B1,
        B2,
        dim_to_compute_slepians,
        c_complex,
        scale_lower,
        kernel_lower,
        scale_upper,
        kernel_upper,
    )
    W_cat = np.concatenate([W_joint.atoms_flat, W_sep.atoms_flat], axis=1)
    return W_cat


class HodgeletsPE(BasePositionalEncodings):
    def generate_positional_encodings(
        self,
        t_complex: CellComplex | SimplicialComplex | CellComplexBRep,
        length_positional_encodings: int,
    ) -> dict[int, Float[torch.Tensor, "n_dim length_positional_encodings"]]:
        pe = dict()
        for dim in range(t_complex.dim + 1):
            pes = hodgelets_positional_encoding(
                t_complex=t_complex,
                dim_positional_encodings=dim,
                length_pos_enc=length_positional_encodings,
            )
            pe[dim] = torch.tensor(pes, dtype=torch.float32)
        return pe


def hodgelets_positional_encoding(
    t_complex: CellComplex | SimplicialComplex | CellComplexBRep,
    dim_positional_encodings: int,
    length_pos_enc: int,
    padding=True,
):
    if isinstance(t_complex, SimplicialComplex):
        raise NotImplementedError("SimplicialComplex not supported yet.")
    elif isinstance(t_complex, CellComplexBRep):
        raise NotImplementedError("CellComplexBRep not supported yet.")
    if t_complex.dim == 0 and dim_positional_encodings == 0:
        return np.zeros(shape=(t_complex.shape[0], length_pos_enc))
    hodgelets = get_hodgelets(t_complex, dim_positional_encodings)
    return pad_atoms_if_needed(hodgelets, length_pos_enc, padding)
