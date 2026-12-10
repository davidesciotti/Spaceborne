"""Class for reading in data in various formats"""

import itertools
import os
from pathlib import Path

import healpy as hp
import numpy as np

from spaceborne import constants as const


def get_file_ext(path: str) -> str:
    """Lowercase file extension, with gzipped FITS (.fits.gz) mapped to '.fits'
    (fitsio/cfitsio, hence euclidlib, read these transparently)"""
    suffixes = [s.lower() for s in Path(path).suffixes]
    if suffixes[-2:] == ['.fits', '.gz']:
        return '.fits'
    return suffixes[-1] if suffixes else ''


def load_weight_map_fits(path: str) -> np.ndarray:

    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} does not exist.')

    extension = Path(path).suffix.lower()
    if extension != '.fits':
        raise ValueError(f'Weight map file must be a .fits file, got {extension}')

    weight_map_arr = hp.read_map(path, field=None)
    # ensure it's 2D, even for single-bin maps
    weight_map_arr = np.atleast_2d(weight_map_arr)

    # sanity checks
    # (note that in principle hp.read_map(field=None) returns 1D for a single-bin
    # (zbins=1) file)
    if weight_map_arr.ndim != 2:
        raise ValueError(
            'Weight map FITS file should contain a 2D array with shape (zbins, npix)'
        )
    if np.any(weight_map_arr < 0):
        raise ValueError('Weight maps contain negative values')

    return weight_map_arr


def load_footprint(path: str, nside: int) -> np.ndarray:

    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} does not exist.')

    p = Path(path)
    suffixes = [s.lower() for s in p.suffixes]
    is_fits = suffixes[-1:] == ['.fits'] or suffixes[-2:] == ['.fits', '.gz']
    is_npy = suffixes[-1:] == ['.npy']

    if is_fits:
        try:
            # function provided by VMPZ to read very high resolution map
            # and downgrade it on the fly
            footprint = _read_masking_map(path, nside)
        except ValueError:
            footprint = hp.read_map(path)

    elif is_npy:
        footprint = np.load(path, allow_pickle=False)

    else:
        raise ValueError(
            f'Unsupported file format for mask file: {path} '
            'Supported formats are .fits, .fits.gz and .npy'
        )

    return footprint


def _read_masking_map(path, nside, *, nest=False):
    """
    Read a HEALPix map in "partial" format from *path* and return it at
    resolution *nside*.

    The returned NSIDE cannot be larger than the NSIDE of the stored
    map.

    If *nest* is true, returns the map in NESTED ordering.
    """
    import fitsio

    data, header = fitsio.read(path, header=True)
    nside_in = header['NSIDE']
    fact = (nside_in // nside) ** 2
    if fact == 0:
        raise ValueError(f'requested NSIDE={nside} greater than map NSIDE={nside_in}')
    out = np.zeros(12 * nside**2)
    ipix, wht = data['PIXEL'], data['WEIGHT']
    order = header['ORDERING']
    if order == 'RING':
        ipix = hp.ring2nest(nside_in, ipix)
    elif order != 'NESTED':
        raise ValueError(f'unknown pixel ordering {order} in map')
    ipix = ipix // fact
    if not nest:
        ipix = hp.nest2ring(nside, ipix)
    np.add.at(out, ipix, wht / fact)
    return out


def load_nz_euclidlib(nz_filename):
    """basically, this function turns the nz dict into a np array"""
    import euclidlib as el

    if hasattr(el, 'photo') and hasattr(el.photo, 'redshift_distributions'):
        z, nz = el.photo.redshift_distributions(nz_filename)
    elif hasattr(el, 'phz') and hasattr(el.phz, 'redshift_distributions'):
        z, nz = el.phz.redshift_distributions(nz_filename)
    else:
        raise AttributeError(
            'euclidlib does not have photo.redshift_distributions or '
            'phz.redshift_distributions'
        )

    nztab = np.zeros((len(z), len(nz)))
    for zi in nz:
        nztab[:, zi - 1] = nz[zi]  # array is 0-based, dict is 1-based
    return z, nztab


def import_cl_tab(cl_tab_in: np.ndarray):
    assert cl_tab_in.shape[1] == 4, 'input cls should have 4 columns'
    assert np.min(cl_tab_in[:, 1]) == 0, (
        'tomographic redshift indices should start from 0'
    )
    assert np.min(cl_tab_in[:, 2]) == 0, (
        'tomographic redshift indices should start from 0'
    )
    assert np.max(cl_tab_in[:, 1]) == np.max(cl_tab_in[:, 2]), (
        'tomographic redshift indices should be \
        the same for both z_i and z_j'
    )

    zbins = int(np.max(cl_tab_in[:, 1]) + 1)
    ell_values = np.unique(cl_tab_in[:, 0])

    cl_3d = np.zeros((len(ell_values), zbins, zbins))

    for row in range(cl_tab_in.shape[0]):
        ell_val, zi, zj = (
            cl_tab_in[row, 0],
            int(cl_tab_in[row, 1]),
            int(cl_tab_in[row, 2]),
        )

        ell_ix = np.where(np.isclose(ell_values, ell_val, atol=0, rtol=1e-4))[0][0]

        cl_3d[ell_ix, zi, zj] = cl_tab_in[row, 3]

    return ell_values, cl_3d


def check_cl_symm(cl_3d):
    """To check that the input auto-cls are symmetric"""
    for ell in range(cl_3d.shape[0]):
        np.testing.assert_allclose(
            cl_3d[ell],
            cl_3d[ell].T,
            atol=0,
            rtol=1e-4,
            err_msg='cl_3d is not symmetric',
        )


def load_cl_euclidlib(filename, key_a, key_b):
    import euclidlib as el

    # checks
    assert get_file_ext(filename) == '.fits', 'filename must end with .fits(.gz)'
    assert key_a in ['SHE', 'POS'], 'key_a must be "SHE" or "POS"'
    assert key_b in ['SHE', 'POS'], 'key_b must be "SHE" or "POS"'

    is_auto_spectrum = key_a == key_b

    # import .fits using euclidlib
    # try:
    #     cl_dict = el.photo.harmonic_space.angular_power_spectra(filename)
    # except AttributeError:
    # cl_dict = el.photo.angular_power_spectra(filename)
    cl_dict = el.le3.pk_wl.angular_power_spectra(filename)

    # additional check: make sure the dict is not empty for the required key combination
    pair_keys = [k for k in cl_dict if k[0] == key_a and k[1] == key_b]
    if not pair_keys:
        raise KeyError(f'No spectra found for ({key_a}, {key_b}) in {filename}')

    # extract ells
    ells = cl_dict[key_a, key_b, 1, 1].ell

    nbl = ells.size

    # extract zbins (check consistency of columns first)
    zbins_i = max(i[2] for i in pair_keys)
    zbins_j = max(i[3] for i in pair_keys)
    assert zbins_i == zbins_j, 'zbins are not the same for all columns'
    zbins = zbins_i

    # check that they match no matter the redshift bin combination
    triu_ix = np.triu_indices(zbins)

    idxs = (
        zip(*triu_ix, strict=True)
        if is_auto_spectrum
        else itertools.product(range(zbins), range(zbins))
    )

    for zi, zj in idxs:
        assert np.all(ells == cl_dict[key_a, key_b, zi + 1, zj + 1].ell), (
            'ells are not the same for (zi, zj) combinations'
        )

    # populate 3D array
    cl_3d = np.zeros((nbl, zbins, zbins))
    for zi, zj in itertools.product(range(zbins), range(zbins)):
        args = (cl_dict, key_a, key_b, zi + 1, zj + 1)
        if zj >= zi:
            cl_3d[:, zi, zj] = _select_spin_component(*args)
        elif is_auto_spectrum:
            cl_3d[:, zi, zj] = cl_3d[:, zj, zi]
        else:
            cl_3d[:, zi, zj] = _select_spin_component(*args)

    return ells, cl_3d


def _select_spin_component(cl_dict, key_a, key_b, ziplus1, zjplus1):
    """Selects the spin components, aka homogenises the dimensions to assign data to
    cl_3d.
    Important note: E-modes are hardcoded at the moment;
    index 1 is for B modes, but you would have to change the structure of the cl_5d
    array (at the moment it's:
    cl_5d[0, 0, ...] = SHE_E x SHE_E
    cl_5d[1, 0, ...] = POS   x SHE_E
    cl_5d[0, 1, ...] = SHE_E x POS
    cl_5d[1, 1, ...] = POS   x POS
    BUT: Theory B modes should always be 0...
    """
    cl_array = cl_dict[(key_a, key_b, ziplus1, zjplus1)].array

    # in case there are no B modes, e.g. in the input spectra passed by Guada
    if cl_array.ndim == 1:
        return cl_array

    if key_a == 'POS' and key_b == 'POS':
        return cl_array  # POS x POS
    elif (key_a == 'POS' and key_b == 'SHE') or (key_a == 'SHE' and key_b == 'POS'):
        return cl_array[0]  # POS × E
    elif key_a == 'SHE' and key_b == 'SHE':
        return cl_array[0][0]  # E × E
    else:
        raise ValueError(f'Unexpected probe combination: {key_a}, {key_b}')


def cov_sb_10d_to_heracles_dict(cov_term_dict, squeeze):
    """
    SB = 'Spaceborne'
    HC = 'Heracles'

    this dictionary specifies, within the 2 axes assigned to SHE, which ones
    correspond to the E and B modes. This is not used since the analytical covariance
    has no B modes.
    This is also the reason why, regardless of probe and spin, the values are
    stored in the 0-th index, i.e. arr_out[0, 0, 0, 0, :, :]
    she_spin_dict = {
        'E': 0,
        'B': 1,
    }
    """

    from heracles.result import Result

    cov_dict_out = {}

    for probe_2tpl in cov_term_dict:
        if probe_2tpl == '3x2pt':
            continue  # skip the 3x2pt entry

        cov_6d = cov_term_dict[probe_2tpl]['6d']

        # get nbl and zbins (no check is performed here on the homogeneity of these
        # across different probe combinations)
        zbins = cov_term_dict[probe_2tpl]['6d'].shape[-1]
        nbl = cov_term_dict[probe_2tpl]['6d'].shape[0]

        # some quick and dirty sanity checks
        assert cov_6d.ndim == 6, 'input covariance is not 10-dimensional'
        assert cov_6d.shape[0] == cov_6d.shape[1], (
            "The dimensions of the first 2 axes don't match"
        )
        assert (
            cov_6d.shape[2] == cov_6d.shape[3] == cov_6d.shape[4] == cov_6d.shape[5]
        ), "The dimensions of the last 4 axes don't match"

        # extract probe strings
        probe_ab, probe_cd = probe_2tpl
        probe_a, probe_b = probe_ab
        probe_c, probe_d = probe_cd

        probe_a_hc = const.HC_PROBE_NAME_SB_TO_HERACLES[probe_a]
        probe_b_hc = const.HC_PROBE_NAME_SB_TO_HERACLES[probe_b]
        probe_c_hc = const.HC_PROBE_NAME_SB_TO_HERACLES[probe_c]
        probe_d_hc = const.HC_PROBE_NAME_SB_TO_HERACLES[probe_d]

        # get probe dimensions
        probe_a_dims = const.HS_PROBE_DIMS_DICT_HERACLES[probe_a_hc]
        probe_b_dims = const.HS_PROBE_DIMS_DICT_HERACLES[probe_b_hc]
        probe_c_dims = const.HS_PROBE_DIMS_DICT_HERACLES[probe_c_hc]
        probe_d_dims = const.HS_PROBE_DIMS_DICT_HERACLES[probe_d_hc]

        # create list of probe strings (with HC naming)
        probe_name_list_hc = [probe_a_hc, probe_b_hc, probe_c_hc, probe_d_hc]

        for zi, zj, zk, zl in itertools.product(range(zbins), repeat=4):
            # instantiate array with the 4 additional axes for the spins
            arr_out = np.zeros(
                shape=(probe_a_dims, probe_b_dims, probe_c_dims, probe_d_dims, nbl, nbl)
            )

            # since only SHE_B goes in the 1 index, all ell1, ell2 arrays are stored
            # in the 0 index
            arr_out[0, 0, 0, 0, :, :] = cov_6d[:, :, zi, zj, zk, zl]

            if squeeze:
                # Remove singleton dimensions if required
                arr_out = np.squeeze(arr_out)

                # Now pass the axes of the ell1, ell2 indices to the heracles Result
                # class. Since we are removing the singleton dimensions, we need to
                # find the index of the first "surviving" axis
                # (i.e., the first axis with dimension > 1, i.e., SHE).
                # Then, the second one will just be the next index (we never deal
                # with more complicated cases here)

                # Jaime's example:
                # cov_dict = \
                # {('POS', 'POS', 'POS', 'POS', 1, 1, 1, 1): Result(axis=(0, 1)),
                # ('POS', 'POS', 'POS', 'SHE', 1, 1, 1, 1): Result(axis=(1, 2)),
                # ('POS', 'POS', 'SHE', 'SHE', 1, 1, 1, 1): Result(axis=(2, 3)),
                # ('POS', 'SHE', 'SHE', 'SHE', 1, 1, 1, 1): Result(axis=(3, 4)),
                # ('SHE', 'SHE', 'SHE', 'SHE', 1, 1, 1, 1): Result(axis=(4, 5))}

                ax1 = probe_name_list_hc.count('SHE')

            else:
                # If the singleton dimensions are not removed, the ell1, ell2
                # axes are always the last two, after the 4 spin axes
                ax1 = len(probe_name_list_hc)

            ax2 = ax1 + 1

            # old
            # cov_dict[
            #     (probe_a_str, probe_b_str,
            #     probe_c_str, probe_d_str,
            #     zi, zj, zk, zl)
            # ] = arr_out

            # new. Heracles/euclidlib tomographic bin keys are 1-based
            cov_dict_out[
                (probe_a_hc, probe_b_hc,
                probe_c_hc, probe_d_hc,
                zi + 1, zj + 1, zk + 1, zl + 1)
            ] = Result(arr_out, axis=(ax1, ax2))  # fmt: skip

    return cov_dict_out


def first_element_of_leading_axes(arr: np.ndarray) -> np.ndarray:
    """Helper function to return arr[0, 0, ..., :, :] for any
    array with ≥2 dimensions."""
    if arr.ndim < 2:
        raise ValueError('Array must have at least two dimensions')
    return arr[(0,) * (arr.ndim - 2) + (slice(None), slice(None))]


def check_ells_for_spline(ells):
    """Make sure ells are sorted and unique for spline interpolation"""
    assert np.all(np.diff(ells) > 0), 'ells are not sorted'
    assert len(np.unique(ells)) == len(ells), 'ells are not unique'


class IOHandler:
    """Handles loading of input data (n(z) and Cls) from various file formats.

    Supports both Spaceborne (.txt/.dat/.ascii) and Euclidlib (.fits) formats,
    automatically detecting the format based on file extensions.

    Args:
        cfg: Configuration dictionary
        pvt_cfg: Private configuration dictionary

    """

    def __init__(self, cfg, pvt_cfg):
        self.cfg = cfg
        self.pvt_cfg = pvt_cfg
        self.cl_cfg = cfg['C_ell']
        self.output_path = cfg['misc']['output_path']
        self.cov_filename = cfg['covariance']['cov_filename']
        self.probe_selection = cfg['probe_selection']
        self.ells_WL_in, self.cl_ll_3d_in = None, None
        self.ells_XC_in, self.cl_gl_3d_in = None, None
        self.ells_GC_in, self.cl_gg_3d_in = None, None
        self.set_needed_input_cls()

    def set_needed_input_cls(self):
        """Sets which Cls the requested probes need (cl_needed), and which of these
        are read from input files (input_cl_needed). Both map 'LL'/'GL'/'GG' to bool.
        """

        self.cl_needed = {}

        # set which Cls (input or internally-generated) are needed based on the
        # probe selection (careful about the cross-covariance case!)
        ps = self.cfg['probe_selection']
        if self.cfg['probe_selection']['space'] == 'harmonic':
            self.cl_needed['LL'] = ps['LL'] or ps['GL']
            self.cl_needed['GL'] = ps['GL'] or (
                ps['cross_cov'] and ps['LL'] and ps['GG']
            )
            self.cl_needed['GG'] = ps['GG'] or ps['GL']

        elif self.cfg['probe_selection']['space'] == 'real':
            self.cl_needed['LL'] = ps['xip'] or ps['xim'] or ps['gt']
            self.cl_needed['GL'] = ps['gt'] or (
                ps['cross_cov'] and (ps['xip'] or ps['xim']) and ps['w']
            )
            self.cl_needed['GG'] = ps['w'] or ps['gt']

        elif self.cfg['probe_selection']['space'] == 'cosebis':
            self.cl_needed['LL'] = ps['En'] or ps['Bn']
            self.cl_needed['GL'] = False
            self.cl_needed['GG'] = False

        else:
            raise ValueError(
                'Unsupported space for probe selection: '
                f'{self.cfg["probe_selection"]["space"]}'
            )

        use_input = self.cfg['C_ell']['use_input_cls']
        self.input_cl_needed = {
            p: use_input and needed for p, needed in self.cl_needed.items()
        }

    def print_cl_path(self):
        """Print the path of the input Cl files"""
        if self.input_cl_needed['LL']:
            print(f'Using input Cls for LL from file\n{self.cl_cfg["cl_LL_filename"]}')
        if self.input_cl_needed['GL']:
            print(f'Using input Cls for GGL from file\n{self.cl_cfg["cl_GL_filename"]}')
        if self.input_cl_needed['GG']:
            print(f'Using input Cls for GG from file\n{self.cl_cfg["cl_GG_filename"]}')

    def get_nz_fmt(self):
        """Get the format of the input nz files"""

        ext_src = get_file_ext(self.cfg['nz']['nz_sources_filename'])
        ext_lns = get_file_ext(self.cfg['nz']['nz_lenses_filename'])

        if ext_src == ext_lns and ext_src in ('.txt', '.dat', '.ascii'):
            self.nz_fmt = 'spaceborne'

        elif ext_src == ext_lns == '.fits':
            self.nz_fmt = 'euclidlib'

        else:
            raise ValueError(
                'Unsupported or inconsistent format for input nz: all input files '
                'should use the .txt, .dat, .ascii, .fits or .fits.gz extensions '
                '(and all extensions must be the same)'
            )

    def get_cl_fmt(self):
        """Get the format of the input cl files"""

        cl_filenames_to_check = []
        if self.input_cl_needed['LL']:
            cl_filenames_to_check.append(self.cl_cfg['cl_LL_filename'])
        if self.input_cl_needed['GL']:
            cl_filenames_to_check.append(self.cl_cfg['cl_GL_filename'])
        if self.input_cl_needed['GG']:
            cl_filenames_to_check.append(self.cl_cfg['cl_GG_filename'])

        if self.cl_cfg['use_input_cls']:
            assert cl_filenames_to_check, (
                'No Cl filenames provided for the selected probes'
            )
            extensions = [get_file_ext(fname) for fname in cl_filenames_to_check]
            assert all(
                ext in ['.txt', '.dat', '.ascii', '.fits'] for ext in extensions
            ), 'Input Cl filenames must end with .txt, .dat, .ascii, .fits or .fits.gz'
            assert all(x == extensions[0] for x in extensions), (
                'All input Cl files must have the same extension'
            )

            if (
                all(ext == '.txt' for ext in extensions)
                or all(ext == '.dat' for ext in extensions)
                or all(ext == '.ascii' for ext in extensions)
            ):
                self.cl_fmt = 'spaceborne'

            elif all(ext == '.fits' for ext in extensions):
                self.cl_fmt = 'euclidlib'

            else:
                raise ValueError(
                    'Unsupported or inconsistent format for input cls: all input files '
                    'should use the .txt, .dat, .ascii, .fits or .fits.gz extensions '
                    '(and all extensions must be the same)'
                )
        else:
            self.cl_fmt = None

    def load_nz(self):
        """Wrapper for loading nz files"""
        if self.nz_fmt == 'spaceborne':
            self._load_nz_sb()
        elif self.nz_fmt == 'euclidlib':
            self._load_nz_el()

    def _load_nz_sb(self):
        # The shape of these input files should be `(zpoints, zbins + 1)`, with `zpoints` the
        # number of points over which the distribution is measured and zbins the number of
        # redshift bins. The first column should contain the redshifts values.
        # We also define:
        # - `nz_full`: nz table including a column for the z values
        # - `nz`:      nz table excluding a column for the z values
        # - `nz_original`: nz table as imported (it may be subjected to shifts later on)
        nz_src_tab_full = np.genfromtxt(self.cfg['nz']['nz_sources_filename'])
        nz_lns_tab_full = np.genfromtxt(self.cfg['nz']['nz_lenses_filename'])
        self.zgrid_nz_src = nz_src_tab_full[:, 0]
        self.zgrid_nz_lns = nz_lns_tab_full[:, 0]
        self.nz_src = nz_src_tab_full[:, 1:]
        self.nz_lns = nz_lns_tab_full[:, 1:]

    def _load_nz_el(self):
        """This is just to assign src and lns data to self"""
        self.zgrid_nz_src, self.nz_src = load_nz_euclidlib(
            self.cfg['nz']['nz_sources_filename']
        )
        self.zgrid_nz_lns, self.nz_lns = load_nz_euclidlib(
            self.cfg['nz']['nz_lenses_filename']
        )

    def load_cls(self):
        """Wrapper for loading cl files, which calls either the sb or el reading
        routines
        """
        if self.cl_fmt == 'spaceborne':
            self._load_cls_sb()
        elif self.cl_fmt == 'euclidlib':
            self._load_cls_el()

        # check symmetry
        for cl_auto in [self.cl_ll_3d_in, self.cl_gg_3d_in]:
            if cl_auto is not None:
                check_cl_symm(cl_auto)

    def _load_cls_sb(self):

        if self.input_cl_needed['LL']:
            print(f'Using input Cls for LL from file\n{self.cl_cfg["cl_LL_filename"]}')
            cl_ll_tab = np.genfromtxt(self.cl_cfg['cl_LL_filename'])
            self.ells_WL_in, self.cl_ll_3d_in = import_cl_tab(cl_ll_tab)
        if self.input_cl_needed['GL']:
            print(f'Using input Cls for GGL from file\n{self.cl_cfg["cl_GL_filename"]}')
            cl_gl_tab = np.genfromtxt(self.cl_cfg['cl_GL_filename'])
            self.ells_XC_in, self.cl_gl_3d_in = import_cl_tab(cl_gl_tab)
        if self.input_cl_needed['GG']:
            print(f'Using input Cls for GG from file\n{self.cl_cfg["cl_GG_filename"]}')
            cl_gg_tab = np.genfromtxt(self.cl_cfg['cl_GG_filename'])
            self.ells_GC_in, self.cl_gg_3d_in = import_cl_tab(cl_gg_tab)

    def _load_cls_el(self):

        if self.input_cl_needed['LL']:
            print(f'Using input Cls for LL from file\n{self.cl_cfg["cl_LL_filename"]}')
            self.ells_WL_in, self.cl_ll_3d_in = load_cl_euclidlib(
                self.cl_cfg['cl_LL_filename'], 'SHE', 'SHE'
            )
        if self.input_cl_needed['GL']:
            print(f'Using input Cls for GGL from file\n{self.cl_cfg["cl_GL_filename"]}')
            self.ells_XC_in, self.cl_gl_3d_in = load_cl_euclidlib(
                self.cl_cfg['cl_GL_filename'], 'POS', 'SHE'
            )
        if self.input_cl_needed['GG']:
            print(f'Using input Cls for GG from file\n{self.cl_cfg["cl_GG_filename"]}')
            self.ells_GC_in, self.cl_gg_3d_in = load_cl_euclidlib(
                self.cl_cfg['cl_GG_filename'], 'POS', 'POS'
            )

    def check_ells_in(self, ell_obj):
        """Make sure ells are sorted and unique for spline interpolation"""
        for _ells in [
            self.ells_WL_in,
            ell_obj.ells_WL,
            self.ells_XC_in,
            ell_obj.ells_XC,
            self.ells_GC_in,
            ell_obj.ells_GC,
        ]:
            if _ells is not None:
                check_ells_for_spline(_ells)

    def save_cov_euclidlib(self, cov_dict: dict):
        """Helper function to save the covariance in the heracles/cloelikeeuclidlib
        .fits format. Works only for the harmonic-space covariance for the moment.
        """

        def save_term(cov_10d, term_name):
            """Helper to make the code more readable"""
            cov_hc_dict = cov_sb_10d_to_heracles_dict(cov_10d, squeeze=True)
            heracles.io.write(
                f'{self.output_path}/{self.cov_filename}_{term_name}.fits', cov_hc_dict
            )

        # sanity checks
        assert self.cfg['covariance']['save_cov_fits'], (
            'cfg["covariance"]["save_cov_fits"] should be True to '
            'save covariance in .fits format'
        )
        assert self.cfg['probe_selection']['space'] == 'harmonic', (
            'cfg["probe_selection"]["space"] should be "harmonic" to '
            'save covariance in .fits format'
        )

        try:
            import heracles
        except ImportError:
            print(
                '\nError occurred while importing heracles.\n'
                'This is probably due to an incompatibility between heracles and '
                'scipy. Try downgrading scipy to <1.15 and see if the '
                'issue persists.\n\n'
            )
            raise

        for term, cov in cov_dict.items():
            save_term(cov, term)
