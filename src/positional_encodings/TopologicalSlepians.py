# written by T. Mitchell Roddenberry, July 2021.
# Modified by Claudio Battiloro et al. for Topological Slepians.
# Modified for Cell Complex transformers.


import numpy as np
import torch
from jaxtyping import Float
from toponetx.classes import CellComplex
from toponetx.classes import SimplicialComplex

from CellComplexCombinatorics import cc_incidence_matrix
from datasets.cv.brep.CellComplexBRep import CellComplexBRep
from datasets.cv.brep.CombinatoricsBrep import get_boundary_matrix as get_boundary_matrix_brep
from positional_encodings.BasePositionalEncodings import BasePositionalEncodings
from positional_encodings.SignalProcessing import pad_atoms_if_needed


def compute_b1b2_boundary_matrices(c_complex: CellComplex | SimplicialComplex | CellComplexBRep):
    if isinstance(c_complex, SimplicialComplex):
        B2 = c_complex.incidence_matrix(rank=2, signed=True).todense()
        B1 = c_complex.incidence_matrix(rank=1, signed=True).todense()
    elif isinstance(c_complex, CellComplexBRep):
        B2 = get_boundary_matrix_brep(cell_complex=c_complex, dim=2).todense()
        B1 = get_boundary_matrix_brep(cell_complex=c_complex, dim=1).todense()
    else:
        B2 = cc_incidence_matrix(c_complex, rank=2, signed=True).todense()
        B1 = cc_incidence_matrix(c_complex, rank=1, signed=True).todense()
    return B1, B2


def _hodge_laplacians_for_specific_dimension(B_k, B_k_plus_one):
    L_lower = L_upper = None

    if B_k is not None:
        L_lower = B_k.T @ B_k
    if B_k_plus_one is not None:
        L_upper = B_k_plus_one @ B_k_plus_one.T
    if B_k is None and B_k_plus_one is None:
        raise ValueError("B1 and B2 can not both be None")

    if L_lower is not None and L_upper is not None:
        L = L_lower + L_upper
    elif L_lower is not None:
        L = L_lower
    elif L_upper is not None:
        L = L_upper

    return L, L_upper, L_lower


def compute_hodge_laplacian(B1, B2, dim):
    if dim == 0:
        return _hodge_laplacians_for_specific_dimension(None, B1)
    elif dim == 1:
        return _hodge_laplacians_for_specific_dimension(B1, B2)
    elif dim == 2:
        return _hodge_laplacians_for_specific_dimension(B2, None)


def sort_rows(G):
    # helper function
    # sort each row of the argument
    return np.sort(G, axis=1)[:, ::-1]


class TopologicalSlepians:

    def __init__(self, B1, B2, dim, S=None, F=None, top_K=None):
        # It contains the Hodge Laplacian for dimension = dim
        self.L, self.L_upper, self.L_lower = compute_hodge_laplacian(B1, B2, dim)
        self.eigenvals, self.U = np.linalg.eigh(
            self.L
        )  # Eigenvalues and eigenvectors of the Hodge Laplacian
        self.idx = self.eigenvals.argsort()[
                   ::-1
                   ]  # Sorting the eigenvalues' indices in descending order w.r.t.
        # their eigenvalues
        self.eigenvals = self.eigenvals[
            self.idx
        ]  # Sorting the eigenvalues in descending order
        self.U = self.U[
                 :, self.idx
                 ]  # Also sorting the eigenvectors in descending order w.r.t. their eigenvalues
        self.top_K = top_K

        # Harmonic
        idx_harm = abs(self.eigenvals) < 1e-12
        if sum(idx_harm) > 0:
            self.atoms_har_np = self.U[:, idx_harm]

        self.atoms_sol = []
        self.Sigma_sol = np.diag(F[0][:, 0])
        self.atoms_irr = []
        self.Sigma_irr = np.diag(F[1][:, 0])
        self.B_sol = self.U @ self.Sigma_sol @ self.U.T
        self.B_irr = self.U @ self.Sigma_irr @ self.U.T
        for e_set in range(
                max(
                    len(S[0]) if S[0] is not None else 0,
                    len(S[1]) if S[1] is not None else 0,
                )
        ):
            try:
                if S[0] is not None and (e_set < len(S[0])):
                    # Solenoidal
                    self.D = np.diag(S[0][e_set])
                    self.X = self.B_sol @ self.D @ self.B_sol
                    self.X = (self.X + self.X.T) / 2
                    self.eigenvals, self.atoms_tmp = np.linalg.eigh(self.X)
                    self.eigenvals[abs(self.eigenvals) < 1e-8] = 0
                    self.idx = self.eigenvals.argsort()[::-1]
                    self.eigenvals = self.eigenvals[self.idx]
                    self.atoms_tmp = self.atoms_tmp[:, self.idx]
                    X_rank = np.linalg.matrix_rank(self.X)
                    if self.top_K is not None and self.top_K < X_rank:
                        self.atoms_sol.append(self.atoms_tmp[:, 0: self.top_K])
                    else:
                        self.atoms_sol.append(self.atoms_tmp[:, self.eigenvals != 0])
            except Exception as e:
                print(e)

            try:
                if S[1] is not None and (e_set < len(S[1])):
                    # Irrotational
                    self.D = np.diag(S[1][e_set])
                    self.B = self.U @ self.Sigma_irr @ self.U.T
                    self.X = self.B_irr @ self.D @ self.B_irr
                    self.X = (self.X + self.X.T) / 2
                    self.eigenvals, self.atoms_tmp = np.linalg.eigh(self.X)
                    self.eigenvals[abs(self.eigenvals) < 1e-8] = 0
                    self.idx = self.eigenvals.argsort()[::-1]
                    self.eigenvals = self.eigenvals[self.idx]
                    self.atoms_tmp = self.atoms_tmp[:, self.idx]
                    X_rank = np.linalg.matrix_rank(self.X)
                    if self.top_K is not None and self.top_K < X_rank:
                        self.atoms_irr.append(self.atoms_tmp[:, 0: self.top_K])
                    else:
                        self.atoms_irr.append(self.atoms_tmp[:, self.eigenvals != 0])
            except Exception as e:
                print(e)

        self.atoms_irr_np = (
            np.concatenate(self.atoms_irr, axis=1) if len(self.atoms_irr) > 0 else None
        )
        self.atoms_sol_np = (
            np.concatenate(self.atoms_sol, axis=1) if len(self.atoms_sol) > 0 else None
        )
        # Overcomplete Dictionary
        if sum(idx_harm) > 0:
            atoms_to_concatenate = [
                self.atoms_sol_np,
                self.atoms_irr_np,
                self.atoms_har_np,
            ]
            atoms_to_concatenate = [x for x in atoms_to_concatenate if x is not None]
            self.atoms_flat = np.hstack(
                list(filter(lambda x: x is not None, atoms_to_concatenate))
            )
        else:
            atoms_to_concatenate = [self.atoms_sol_np, self.atoms_irr_np]
            atoms_to_concatenate = [x for x in atoms_to_concatenate if x is not None]
            self.atoms_flat = np.hstack(atoms_to_concatenate)
        # if np.linalg.matrix_rank(self.atoms_flat) < B2.shape[1]:
        #    # print("Rank Not sufficient! Exiting...")
        #    self.full_rank = 0
        # else:
        #    self.full_rank = 1
        self.atoms_flat[abs(self.atoms_flat) < 1e-12] = 1e-7


def get_frequency_mask(B1, B2, dim_to_compute_slepians):
    L, Lup, Ldown = compute_hodge_laplacian(B1, B2, dim_to_compute_slepians)
    N = L.shape[0]
    F_irr = np.zeros((N, 1))
    F_sol = np.zeros((N, 1))

    if dim_to_compute_slepians < 2:
        Lambdaup, Uup = np.linalg.eigh(Lup)
        Lambdaup[np.abs(Lambdaup) < 1e-8] = 0
        Lambdaup = np.round(Lambdaup, 8)

    if dim_to_compute_slepians > 0:
        Lambdadown, Udown = np.linalg.eigh(Ldown)
        Lambdadown[np.abs(Lambdadown) < 1e-8] = 0
        Lambdadown = np.round(Lambdadown, 8)

    d, _ = np.linalg.eigh(L)
    d[np.abs(d) < 1e-8] = 0
    d = np.round(d, 8)
    idx = d.argsort()[::-1]
    d = d[idx]

    for i in range(len(d)):
        if dim_to_compute_slepians < 2:
            if d[i] in Lambdaup and d[i] > 0:  # Solenoidal Frequencies
                F_sol[i] = 1
        if dim_to_compute_slepians > 0:
            if d[i] in Lambdadown and d[i] > 0:  # Irrotational Frequencies
                F_irr[i] = 1
        if dim_to_compute_slepians == 1:
            if d[i] in Lambdaup and d[i] in Lambdadown and d[i] > 0:
                F_sol[i] = 1
                F_irr[i] = 1
    return F_sol, F_irr


def cluster_on_neigh(
        B1,
        B2,
        dim_to_compute_slepians,
        Kup,
        Kdown,
        source_sol,
        source_irr,
        option="One-shot-diffusion",
        step_prog=1,
):
    """
    A function for getting the edge concentration set

    Inputs:
        B1,B2: incidence matrices
        Kup,Kdown: order of the upper and lower neighbourhoods to be computed, respectively
        source_sol,source_irr: binary vectors, if the i-th component is equal to 1, then the (Kup,Kdown)-neighborhoods
        of the i-th edge will be used to compute (upper,lower) edge concentration sets
        option: if "One-shot-diffusion", per each of the chosen source edge (the 1s in source_sol an source_irr),
        the (Kup,Kdown)-neighborhoods are computed and included as edge concentration sets;
        if "Progressive-diffusion", per each of the chosen source edge (the 1s in source_sol an source_irr),
        the k-neighborhoods UP TO (Kup,Kdown)-neighborhoods  are computed and included as edge concentration sets at steps of lenght step_prog
        (e.g. Kup = 4, step_prog = 2 -> 2 and 4 neighborhoods are computed);
    """
    L, Lup, Ldown = compute_hodge_laplacian(B1, B2, dim_to_compute_slepians)
    if option == "One-shot-diffusion":
        if dim_to_compute_slepians < 2:
            LKup = ((np.linalg.matrix_power(Lup, Kup) != 0) * 1)[
                   source_sol == 1, :
                   ].tolist()
        if dim_to_compute_slepians > 0:
            LKdown = ((np.linalg.matrix_power(Ldown, Kdown) != 0) * 1)[
                     source_irr == 1, :
                     ].tolist()
    elif option == "Progressive-diffusion":
        if dim_to_compute_slepians < 2:
            LKup = []
            for k in range(1, Kup + 1, step_prog):
                LKup_tmp = ((np.linalg.matrix_power(Lup, k) != 0) * 1)[
                           source_sol == 1, :
                           ].tolist()
                LKup = LKup + LKup_tmp
        if dim_to_compute_slepians > 0:
            LKdown = []
            for k in range(1, Kdown + 1, step_prog):
                LKdown_tmp = ((np.linalg.matrix_power(Ldown, k) != 0) * 1)[
                             source_irr == 1, :
                             ].tolist()
                LKdown = LKdown + LKdown_tmp
    else:
        raise ValueError("Option not recognized")

    # Checks
    N = L.shape[0]
    if dim_to_compute_slepians < 2:
        sol_edge_cov = np.sum(np.array(LKup), axis=0)
    if dim_to_compute_slepians > 0:
        irr_edge_cov = np.sum(np.array(LKdown), axis=0)

    complete_coverage = 1
    if dim_to_compute_slepians < 2:
        sol_coverage = len(sol_edge_cov.nonzero()[0])
    if dim_to_compute_slepians > 0:
        irr_coverage = len(irr_edge_cov.nonzero()[0])
    if dim_to_compute_slepians < 2:
        if sol_coverage < N:
            complete_coverage = 0
    if dim_to_compute_slepians > 0:
        if irr_coverage < N:
            complete_coverage = 0
    return [
        list(set(tuple(x) for x in LKup)) if dim_to_compute_slepians < 2 else None,
        list(set(tuple(x) for x in LKdown)) if dim_to_compute_slepians > 0 else None,
    ], complete_coverage


def get_topological_slepians(
        c_complex: CellComplex | SimplicialComplex | CellComplexBRep,
        dim_to_compute_slepians: int,
        option="One-shot-diffusion",
        diff_order_sol=1,
        diff_order_irr=1,
        step_prog=1,
):
    B1, B2 = compute_b1b2_boundary_matrices(c_complex)
    F_sol, F_irr = get_frequency_mask(
        B1, B2, dim_to_compute_slepians
    )  # Get frequency bands
    source_sol = np.ones((c_complex.shape[dim_to_compute_slepians],))
    source_irr = np.ones((c_complex.shape[dim_to_compute_slepians],))
    S_neigh, complete_coverage = cluster_on_neigh(
        B1,
        B2,
        dim_to_compute_slepians,
        diff_order_sol,
        diff_order_irr,
        source_sol,
        source_irr,
        option,
        step_prog,
    )
    R = [F_sol, F_irr]
    S = S_neigh
    t_slepians = TopologicalSlepians(B1, B2, dim_to_compute_slepians, S, R)
    return t_slepians.atoms_flat


def topological_slepians_positional_encoding(
        t_complex: CellComplex | SimplicialComplex | CellComplexBRep,
        dim_positional_encodings: int,
        length_pos_enc: int,
        padding=True,
):
    if isinstance(t_complex, SimplicialComplex):
        raise NotImplementedError("SimplicialComplex not supported yet.")
    slepians = get_topological_slepians(t_complex, dim_positional_encodings)
    return pad_atoms_if_needed(slepians, length_pos_enc, padding)


class TopologicalSlepiansPE(BasePositionalEncodings):
    def generate_positional_encodings(
            self,
            t_complex: CellComplex | SimplicialComplex | CellComplexBRep,
            length_positional_encodings: int,
    ) -> dict[int, Float[torch.Tensor, "n_dim length_positional_encodings"]]:
        pe = dict()
        for dim in range(t_complex.dim + 1):
            pes = topological_slepians_positional_encoding(
                t_complex=t_complex,
                dim_positional_encodings=dim,
                length_pos_enc=length_positional_encodings,
            )
            pe[dim] = torch.tensor(pes, dtype=torch.float32)
        return pe
