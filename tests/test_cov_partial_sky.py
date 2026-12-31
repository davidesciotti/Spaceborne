"""Unit tests for spaceborne.cov_partial_sky module."""

import itertools
import multiprocessing
from types import SimpleNamespace

import healpy as hp
import numpy as np
import pytest

from spaceborne import cov_dict as cd
from spaceborne import cov_partial_sky as cps
from spaceborne import sb_lib as sl

nmt = pytest.importorskip('pymaster')

PROBE_PAIRS = ['LL', 'GL', 'GG']
UNIQUE_PROBE_COMBS = ['LLLL', 'LLGL', 'LLGG', 'GLGL', 'GLGG', 'GGGG']


class _SameForAllBins(dict):
    """Footprint-only mode: the same NaMaster object for every z-bin index."""

    def __init__(self, obj):
        super().__init__()
        self.obj = obj

    def __missing__(self, key):
        return self.obj


@pytest.fixture(scope='module')
def nmt_inputs():
    nside, zbins, nbl = 16, 2, 4
    lmax = 3 * nside - 1
    ells = np.arange(lmax + 1)

    theta, _ = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    mask = nmt.mask_apodization((theta < 1.0).astype(float), 10.0, apotype='C1')
    fields = {
        'G': nmt.NmtField(mask, None, spin=0, lmax=lmax),
        'L': nmt.NmtField(mask, None, spin=2, lmax=lmax),
    }
    ell_edges = np.linspace(2, lmax + 1, nbl + 1).astype(int)
    nmt_bin = nmt.NmtBin.from_edges(ell_edges[:-1], ell_edges[1:])

    wsp = {
        probe: _SameForAllBins(
            nmt.NmtWorkspace.from_fields(fields[probe[0]], fields[probe[1]], nmt_bin)
        )
        for probe in PROBE_PAIRS
    }
    cw_dict = {}
    for probe_abcd in UNIQUE_PROBE_COMBS:
        probe_ab, probe_cd = sl.split_probe_name(probe_abcd, space='harmonic')
        cw = nmt.NmtCovarianceWorkspace.from_fields(
            *(fields[probe] for probe in probe_abcd)
        )
        cw_dict[probe_ab, probe_cd] = _SameForAllBins(cw)

    # spectra that differ between (zi, zj) and (zj, zi) for GL, to catch index swaps
    rng = np.random.default_rng(1)
    amp = rng.uniform(0.5, 1.5, size=(6, zbins, zbins))
    amp[[0, 2, 5]] = (amp[[0, 2, 5]] + amp[[0, 2, 5]].transpose(0, 2, 1)) / 2
    shape = 1 / (ells + 10.0)
    cl_tt, cl_te, cl_ee, cl_tb, cl_eb, cl_bb = (
        shape[:, None, None] * amp[i][None] for i in range(6)
    )

    ind = sl.build_full_ind('triu', 'row-major', zbins)
    zpairs_auto, zpairs_cross, _ = sl.get_zpairs(zbins)
    ind_auto = ind[:zpairs_auto]
    ind_cross = ind[zpairs_auto : zpairs_auto + zpairs_cross]

    return {
        'spin0': False,
        'cl_tt': cl_tt,
        'cl_te': cl_te,
        'cl_ee': cl_ee,
        'cl_tb': cl_tb,
        'cl_eb': cl_eb,
        'cl_bb': cl_bb,
        'nbl': nbl,
        'zbins': zbins,
        'ind_dict': {'LL': ind_auto, 'GL': ind_cross, 'GG': ind_auto},
        'cw_dict': cw_dict,
        'wgg_dict': wsp['GG'],
        'wgl_dict': wsp['GL'],
        'wll_dict': wsp['LL'],
        'unique_probe_combs': UNIQUE_PROBE_COMBS,
        'nonreq_probe_combs': [],
        'ells_in': ells,
        'ells_out': (ell_edges[:-1] + ell_edges[1:]) / 2,
        'ells_out_edges': ell_edges,
        'which_binning': 'sum',
        'weights': None,
    }


def _run_nmt_gaussian_cov(nmt_inputs, *, coupled, n_jobs):
    probe_pairs = [(a, b) for a in PROBE_PAIRS for b in PROBE_PAIRS]
    cov_dict = cd.create_cov_dict(
        required_terms=['g'], probe_pairs=probe_pairs, dims=['4d']
    )
    cps.nmt_gaussian_cov(
        cov_dict=cov_dict, coupled=coupled, n_jobs=n_jobs, **nmt_inputs
    )
    return {pair: cov_dict['g'][pair]['4d'] for pair in probe_pairs}


@pytest.mark.skipif(
    multiprocessing.get_start_method() != 'fork', reason='parallel path needs fork'
)
@pytest.mark.parametrize('coupled', [True, False])
def test_nmt_gaussian_cov_parallel_matches_serial(nmt_inputs, coupled):
    cov_serial = _run_nmt_gaussian_cov(nmt_inputs, coupled=coupled, n_jobs=1)
    cov_parallel = _run_nmt_gaussian_cov(nmt_inputs, coupled=coupled, n_jobs=3)

    for pair, cov in cov_serial.items():
        assert np.any(cov), f'{pair} block is empty'
        np.testing.assert_array_equal(cov_parallel[pair], cov, err_msg=str(pair))


# ------------------------------------------------------------------------------------
# CovNaMaster.build_cw: covariance workspaces shared between probes and z bins
# ------------------------------------------------------------------------------------

NSIDE, ZBINS, LMAX = 16, 2, 47
MASK_CASES = ['same_footprint', 'different_footprints', 'weight_maps']


def _smooth_mask(theta_max):
    """Apodised polar cap."""
    theta, _ = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)))
    return nmt.mask_apodization((theta < theta_max).astype(float), 10.0, apotype='C1')


def _build_cov_nmt(mask_case, *, spin0, output_path, load_cache=False):
    """CovNaMaster with fields, workspaces and covariance workspaces already built."""
    footprint_gg = _smooth_mask(1.0)
    footprint_ll = footprint_gg
    if mask_case == 'different_footprints':
        footprint_ll = _smooth_mask(1.3)

    weight_maps_gg, weight_maps_ll = None, None
    if mask_case == 'weight_maps':
        # a different mask in every bin, shape (zbins, npix)
        weight_maps_gg = np.array([_smooth_mask(1.0), _smooth_mask(1.1)])
        weight_maps_ll = np.array([_smooth_mask(1.2), _smooth_mask(1.3)])

    ind = sl.build_full_ind('triu', 'row-major', ZBINS)
    zpairs_auto, zpairs_cross, _ = sl.get_zpairs(ZBINS)
    ind_auto = ind[:zpairs_auto]
    ind_cross = ind[zpairs_auto : zpairs_auto + zpairs_cross]

    cfg = {
        'covariance': {
            'cov_type': 'decoupled',
            'partial_sky_method': 'NaMaster',
            'load_cached_nmt_workspaces': load_cache,
            'save_nmt_wsp_to_cache': not load_cache,
        },
        'precision': {'spin0': spin0},
        'misc': {'output_path': str(output_path)},
    }
    pvt_cfg = {
        'zbins': ZBINS,
        'n_probes': 2,
        'nside': NSIDE,
        'ind_dict': {'LL': ind_auto, 'GL': ind_cross, 'GG': ind_auto},
        'symmetrize_output_dict': {},
        'nonreq_probe_combs_hs': [],
        'req_probe_combs_hs_2d': UNIQUE_PROBE_COMBS,
    }
    cov_nmt = cps.CovNaMaster(
        cfg=cfg,
        pvt_cfg=pvt_cfg,
        ell_obj=SimpleNamespace(ell_max_GC=LMAX - 1, ell_max_WL=LMAX - 1),
        mask_obj_gg=SimpleNamespace(footprint=footprint_gg, weight_maps=weight_maps_gg),
        mask_obj_ll=SimpleNamespace(footprint=footprint_ll, weight_maps=weight_maps_ll),
    )
    cov_nmt.zij_cross_combs = list(itertools.product(range(ZBINS), repeat=2))
    ell_edges = np.linspace(2, LMAX + 1, 5).astype(int)
    cov_nmt.nmt_bin_obj_wsp = nmt.NmtBin.from_edges(ell_edges[:-1], ell_edges[1:])

    cov_nmt.build_fields(LMAX, spin0=spin0)
    cov_nmt.build_wsp()
    cov_nmt.build_cw(UNIQUE_PROBE_COMBS, spin0=spin0)
    return cov_nmt


def _gaussian_cov(cov_nmt, cw, probe_abcd, zijkl, *, spin0):
    """NaMaster covariance of one block, for the covariance workspace cw."""
    spins = [0 if (spin0 or probe == 'G') else 2 for probe in probe_abcd]
    wsp = {'GG': cov_nmt.wgg_dict, 'GL': cov_nmt.wgl_dict, 'LL': cov_nmt.wll_dict}
    cl = 1 / (np.arange(LMAX + 1) + 10.0)

    def spectra(spin_x, spin_y):
        # only the first component (TT, TE or EE) is non-zero
        n_components = {0: 1, 2: 2, 4: 4}[spin_x + spin_y]
        return [cl] + [np.zeros_like(cl)] * (n_components - 1)

    probe_ab, probe_cd = sl.split_probe_name(probe_abcd, space='harmonic')
    zi, zj, zk, zl = zijkl
    return nmt.gaussian_covariance(
        cw,
        *spins,
        cla1b1=spectra(spins[0], spins[2]),
        cla1b2=spectra(spins[0], spins[3]),
        cla2b1=spectra(spins[1], spins[2]),
        cla2b2=spectra(spins[1], spins[3]),
        wa=wsp[probe_ab][zi, zj],
        wb=wsp[probe_cd][zk, zl],
    )


@pytest.mark.filterwarnings('error:The bare constructor')
@pytest.mark.parametrize('spin0', [False, True])
@pytest.mark.parametrize('mask_case', MASK_CASES)
def test_build_cw_matches_direct_computation(mask_case, spin0, tmp_path):
    """build_cw reuses workspaces across probes and bins: each block must be the same
    as with a workspace built from its own four fields."""
    cov_nmt = _build_cov_nmt(mask_case, spin0=spin0, output_path=tmp_path)
    fields = {'G': cov_nmt.fg_dict, 'L': cov_nmt.fl_dict}

    for probe_abcd in UNIQUE_PROBE_COMBS:
        probe_ab, probe_cd = sl.split_probe_name(probe_abcd, space='harmonic')
        for zijkl, cw in cov_nmt.cw_dict[probe_ab, probe_cd].items():
            cw_direct = nmt.NmtCovarianceWorkspace.from_fields(
                *(fields[probe][z] for probe, z in zip(probe_abcd, zijkl, strict=True))
            )
            cov = _gaussian_cov(cov_nmt, cw, probe_abcd, zijkl, spin0=spin0)
            expected = _gaussian_cov(cov_nmt, cw_direct, probe_abcd, zijkl, spin0=spin0)
            assert np.any(expected)
            np.testing.assert_allclose(
                cov,
                expected,
                rtol=0,
                atol=1e-12 * np.abs(expected).max(),
                err_msg=f'{probe_abcd} {zijkl}',
            )


@pytest.mark.filterwarnings('error:The bare constructor')
@pytest.mark.parametrize('spin0', [False, True])
@pytest.mark.parametrize('mask_case', MASK_CASES)
def test_cw_cache_round_trip(mask_case, spin0, tmp_path):
    """Workspaces loaded from the cache give the same covariance as the saved ones."""
    saved = _build_cov_nmt(mask_case, spin0=spin0, output_path=tmp_path)
    saved.save_to_cache(UNIQUE_PROBE_COMBS)
    with pytest.warns(UserWarning, match='loading files from the cache'):
        loaded = _build_cov_nmt(
            mask_case, spin0=spin0, output_path=tmp_path, load_cache=True
        )

    for probe_abcd in UNIQUE_PROBE_COMBS:
        probe_ab, probe_cd = sl.split_probe_name(probe_abcd, space='harmonic')
        cw_saved = saved.cw_dict[probe_ab, probe_cd]
        cw_loaded = loaded.cw_dict[probe_ab, probe_cd]
        assert cw_loaded.keys() == cw_saved.keys()
        for zijkl, cw in cw_saved.items():
            expected = _gaussian_cov(saved, cw, probe_abcd, zijkl, spin0=spin0)
            cov = _gaussian_cov(
                loaded, cw_loaded[zijkl], probe_abcd, zijkl, spin0=spin0
            )
            np.testing.assert_allclose(
                cov,
                expected,
                rtol=0,
                atol=1e-12 * np.abs(expected).max(),
                err_msg=f'{probe_abcd} {zijkl}',
            )
