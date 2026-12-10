import warnings

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl
import scipy
from matplotlib import cm
from pyccl import CCLError
from scipy.integrate import simpson as simps
from scipy.interpolate import CubicSpline, interp1d

from spaceborne import ccl_interface, constants, io_handler
from spaceborne import sb_lib as sl

c = constants.SPEED_OF_LIGHT

dav_to_vinc_par_names = {
    'Om': 'Omega_M',
    'Ob': 'Omega_B',
    'logT': 'HMCode_logT_AGN',
    'ns': 'n_s',
    'ODE': 'Omega_DE',
    's8': 'sigma8',
    'wz': 'w0',
}


def interp_extrap_cls(ells_in, cls_in, ells_out):
    """Interpolate input Cls, shape (n_ell_in, zbins, zbins), onto ells_out.

    - inside the input ell range: cubic spline in log(1 + ell) (log1p allows ell = 0)
    - below it: the first value is held constant, since a power law diverges as
      ell -> 0.
    - above it: power law through the last two input points, i.e. a straight line in
      log-log. Continuing the spline instead blows up. Where the two points differ in
      sign (or one is zero) the last value is held constant.
    """
    cls_out = CubicSpline(np.log1p(ells_in), cls_in, axis=0)(np.log1p(ells_out))

    below = ells_out < ells_in[0]
    cls_out[below] = cls_in[0]

    above = ells_out > ells_in[-1]
    c_prev, c_last = cls_in[-2], cls_in[-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        slope = np.log(c_last / c_prev) / np.log(ells_in[-1] / ells_in[-2])
    slope = np.where(c_prev * c_last > 0, slope, 0.0)
    cls_out[above] = c_last * (ells_out[above, None, None] / ells_in[-1]) ** slope

    return cls_out


def compute_cls_or_interpolate_input_cls(
    ells_out, io_obj, ccl_obj, cfg, zbins, cl_ccl_kwargs, show_warnings: bool = True
):
    # First off, make sure ells are sorted and unique for spline interpolation
    # (if some input cls are not requested the corresponding ells_in will be None,
    # and the check will be skipped for that probe)
    io_handler.check_ells_for_spline(ells_out)

    # Now pre-compute the CCL Cls, I may need them later (this is not very
    # efficient since I may not need all of them, or none altogether,
    # but this function is quite convenient)
    _cl_3x2pt_5d = ccl_interface.compute_cl_3x2pt_5d(
        ccl_obj,
        ells=ells_out,
        zbins=zbins,
        mult_shear_bias=np.array(cfg['C_ell']['mult_shear_bias']),
        cl_ccl_kwargs=cl_ccl_kwargs,
        n_probes_hs=cfg['covariance']['n_probes'],
    )

    # For each probe, either interpolate the input Cls on the requested grid or use
    # the SB ones. Input Cls are extrapolated where the grid exceeds their range (see
    # interp_extrap_cls): the NaMaster grid starts at ell=0, and the other grids may
    # extend above the input ell_max (the NaMaster one is capped to it in main.py).
    # The low-ell extrapolation leaves only the lowest science band's covariance
    # ~few-% sensitive to the (unconstrained) low-ell Cls.
    _io = io_obj
    cl_3d_dict = {}
    for label, need_input, ells_in, cls_in, (a, b) in (
        ('LL', _io.input_cl_needed['LL'], _io.ells_WL_in, _io.cl_ll_3d_in, (0, 0)),
        ('GL', _io.input_cl_needed['GL'], _io.ells_XC_in, _io.cl_gl_3d_in, (1, 0)),
        ('GG', _io.input_cl_needed['GG'], _io.ells_GC_in, _io.cl_gg_3d_in, (1, 1)),
    ):
        if not need_input:
            cl_3d_dict[label] = _cl_3x2pt_5d[a, b]
            continue

        out_of_range = ells_out.min() < ells_in.min() or ells_out.max() > ells_in.max()
        if show_warnings and out_of_range:
            warnings.warn(
                f'Requested ell grid [{ells_out.min()}, {ells_out.max()}] exceeds '
                f'input {label} Cl range [{ells_in.min()}, {ells_in.max()}]; Cls '
                'outside it are extrapolated (power law above, constant below). '
                'Please provide input Cls covering the full requested ell range '
                'for more accurate results.',
                stacklevel=2,
            )
        cl_3d_dict[label] = interp_extrap_cls(ells_in, cls_in, ells_out)

    # construct the usual 5d 3x2pt datavector
    cl_3x2pt_5d = sl.build_cl_3x2pt_5d(
        cl_ll_3d=cl_3d_dict['LL'], cl_gl_3d=cl_3d_dict['GL'], cl_gg_3d=cl_3d_dict['GG']
    )

    return cl_3x2pt_5d


def check_input_cls_vs_sb(
    cl_in_5d: np.ndarray, cl_sb_5d: np.ndarray, rtol: float = 0.1, warn: bool = True
) -> dict:
    """Compare the input Cls with the ones SB computes from the cfg; the non-Gaussian
    terms use the latter, so a mismatch makes G and NG inconsistent.

    For each probe, D_ij(ell) = |C_in - C_SB|_ij / sqrt(C_SB_ii C_SB_jj), with GL
    (lens i, source j) normalised by sqrt(C_GG_ii C_LL_jj). For autos this is the
    relative difference, for cross-spectra the change in the correlation coefficient
    between bins i and j. The check takes the median over ell for each (i, j) pair,
    then the worst pair. Probes not read from file have C_in = C_SB, hence D = 0.

    Args:
        cl_in_5d, cl_sb_5d: Cls used by the code and computed by SB from the cfg,
            shape (2, 2, nbl, zbins, zbins).
        rtol: warning threshold on the worst pair's median over ell of D_ij.
        warn: whether to warn if the threshold is exceeded.

    Returns:
        dict probe -> D_ij(ell), shape (nbl, zbins, zbins).
    """

    assert cl_in_5d.shape == cl_sb_5d.shape, 'input and SB Cls must have same shape'

    cl_ll_autos = np.abs(np.diagonal(cl_sb_5d[0, 0], axis1=1, axis2=2))
    cl_gg_autos = np.abs(np.diagonal(cl_sb_5d[1, 1], axis1=1, axis2=2))

    # normalise by the auto-spectra of the two fields; GL is (lens i, source j)
    norm_ll = np.sqrt(cl_ll_autos[:, :, None] * cl_ll_autos[:, None, :])
    norm_gl = np.sqrt(cl_gg_autos[:, :, None] * cl_ll_autos[:, None, :])
    norm_gg = np.sqrt(cl_gg_autos[:, :, None] * cl_gg_autos[:, None, :])

    diff_ll = np.abs(cl_in_5d[0, 0] - cl_sb_5d[0, 0]) / norm_ll
    diff_gl = np.abs(cl_in_5d[1, 0] - cl_sb_5d[1, 0]) / norm_gl
    diff_gg = np.abs(cl_in_5d[1, 1] - cl_sb_5d[1, 1]) / norm_gg

    for diff, name in ((diff_ll, 'LL'), (diff_gl, 'GL'), (diff_gg, 'GG')):
        if np.any(np.isnan(diff)):
            warnings.warn(
                f'NaN values found in the {name} Cl difference; check input and '
                'Spaceborne Cls.',
                stacklevel=2,
            )
        # median over ell for each (i, j) pair, then take the worst pair
        median_per_pair = np.median(diff, axis=0)
        worst_pair = np.unravel_index(np.argmax(median_per_pair), median_per_pair.shape)
        worst_value = median_per_pair[worst_pair]
        worst_pair = tuple(int(z) for z in worst_pair)
        if warn and worst_value > rtol:
            warnings.warn(
                f'{name} input Cls differ from the Spaceborne ones by up to '
                f'{worst_value:.1%} (median over ell, z pair {worst_pair}). '
                'The non-Gaussian terms use the cfg (cosmology, n(z), IA, galaxy and '
                'magnification bias), so they are inconsistent with the Gaussian term.',
                stacklevel=2,
            )

    return {'LL': diff_ll, 'GL': diff_gl, 'GG': diff_gg}


def normalize_nz(n_z, z):
    integral = simps(y=n_z, x=z, axis=0)
    n_z_norm = n_z / integral
    return n_z_norm


def p_ph(z_p, z, c_in, z_in, sigma_in, c_out, z_out, sigma_out, f_out):
    first_addendum = (
        (1 - f_out)
        / (np.sqrt(2 * np.pi) * sigma_in * (1 + z))
        * np.exp(-0.5 * ((z - c_in * z_p - z_in) / (sigma_in * (1 + z))) ** 2)
    )
    second_addendum = (
        f_out
        / (np.sqrt(2 * np.pi) * sigma_out * (1 + z))
        * np.exp(-0.5 * ((z - c_out * z_p - z_out) / (sigma_out * (1 + z))) ** 2)
    )
    return first_addendum + second_addendum


def nz_smail(z, z_0, n_gal):
    if n_gal is None:
        n_gal = 1
    return n_gal * (z / z_0) ** 2 * np.exp(-((z / z_0) ** (3 / 2)))


def convolve_nz_with_p_ph(
    nz, z_lo, z_hi, z_grid, p_ph_kw, zp_steps=500, normalize=False
):

    # instantiate an integration grid for this z bin
    z_p_grid = np.linspace(z_lo, z_hi, zp_steps)

    # compute gaussian photometric error function p_ph for
    # this z bin (axes are z_p and z)
    p_ph_2d = np.zeros((len(z_p_grid), len(z_grid)))
    for i, z_p in enumerate(z_p_grid):
        p_ph_2d[i, :] = p_ph(z_p, z_grid, **p_ph_kw)

    # integrate over z_p
    integrand = nz[None, :] * p_ph_2d
    integral = simps(y=integrand, x=z_p_grid, axis=0)

    if normalize:
        # integrate over z to get the denominator
        norm = simps(y=integral, x=z_grid, axis=0)
        integral /= norm

    return integral


def f_ia(z, eta_IA, beta_IA, z_pivot_IA, lumin_ratio_func):
    result = ((1 + z) / (1 + z_pivot_IA)) ** eta_IA * (lumin_ratio_func(z)) ** beta_IA
    return result


def b_of_z_analytical(z):
    """Simple analytical prescription for the linear galaxy bias:
    b(z) = sqrt(1 + z)
    """
    return np.sqrt(1 + z)


def b_of_z_fs1_leporifit(z):
    """Fit to the linear galaxy bias measured from FS1"""
    return 0.5125 + 1.377 * z + 0.222 * z**2 - 0.249 * z**3


def b_of_z_fs1_pocinofit(z):
    """Fit to the linear galaxy bias measured from FS1."""
    a, b, c = 0.81, 2.80, 1.02
    return a * z**b / (1 + z) + c


def b_of_z_fs2_fit(z, magcut_lens, poly_fit_values=None):
    if poly_fit_values is not None:
        assert len(poly_fit_values) == 4, 'a list of 4 best-fit values must be passed'
        b0_gal, b1_gal, b2_gal, b3_gal = poly_fit_values

    elif magcut_lens == 24.5:
        b0_gal, b1_gal, b2_gal, b3_gal = 1.33291, -0.72414, 1.0183, -0.14913
    elif magcut_lens == 23:
        b0_gal, b1_gal, b2_gal, b3_gal = 1.88571, -2.73925, 3.24688, -0.73496
    else:
        raise ValueError(
            'magcut_lens, i.e. the limiting magnitude of the GCph sample, must be 23 or 24.5'
        )

    return b0_gal + (b1_gal * z) + (b2_gal * z**2) + (b3_gal * z**3)


def magbias_of_z_fs2_fit(z, magcut_lens, poly_fit_values=None):
    if poly_fit_values is not None:
        assert len(poly_fit_values) == 4, 'a list of 4 best-fit values must be passed'
        b0_mag, b1_mag, b2_mag, b3_mag = poly_fit_values

    elif magcut_lens == 24.5:
        b0_mag, b1_mag, b2_mag, b3_mag = -1.50685, 1.35034, 0.08321, 0.04279
    elif magcut_lens == 23:
        b0_mag, b1_mag, b2_mag, b3_mag = -2.34493, 3.73098, 0.12500, -0.01788
    else:
        raise ValueError(
            'magcut_lens, i.e. the limiting magnitude of the GCph sample, must be 23 or 24.5'
        )

    return b0_mag + (b1_mag * z) + (b2_mag * z**2) + (b3_mag * z**3)


def s_from_b_mag(b_mag):
    """Convert the magnification bias b_mag = 5 * s - 2 (the convention used in the
    config, see https://arxiv.org/pdf/2510.09118) to the logarithmic slope s of the
    lenses' luminosity function, which is the `mag_bias` expected by CCL.
    """
    return (np.asarray(b_mag, dtype=float) + 2) / 5


def s_of_z_fs2_fit(z, magcut_lens, poly_fit_values=None):
    """Wrapper function to output the magnification bias as needed in ccl; function written by Marco"""
    return s_from_b_mag(
        magbias_of_z_fs2_fit(z, magcut_lens, poly_fit_values=poly_fit_values)
    )


def bias_const_per_bin(z, values_per_bin):
    """Redshift-independent bias, with one value per tomographic bin.

    Parameters
    ----------
    z : float or array_like
        Redshift values at which to evaluate the bias.
    values_per_bin : array_like
        Bias value for each tomographic bin, shape (zbins,).

    Returns
    -------
    np.ndarray
        Array of shape (len(z), zbins), with column i equal to values_per_bin[i].

    """
    values_per_bin = np.asarray(values_per_bin, dtype=float)
    assert values_per_bin.ndim == 1, 'values_per_bin must be a 1D array'
    z = np.atleast_1d(z)
    return np.tile(values_per_bin, (z.size, 1))


def b2g_fs2_fit(z):
    """This function has been fitted by Sylvain G. Beauchamps based on FS2 measurements:
    z_meas = [0.395, 0.7849999999999999, 1.1749999999999998, 1.565, 1.9549999999999998, 2.3449999999999998]
    b2_meas = [-0.25209754,  0.14240271,  0.56409318,  1.06597924,  2.84258843,  4.8300518 ]
    """
    c0, c1, c2, c3 = -0.69682803, 1.60320679, -1.31676159, 0.70271383
    b2g_ofz = c0 + c1 * z + c2 * z**2 + c3 * z**3
    return b2g_ofz


def stepwise_bias(z, gal_bias_vs_zmean, z_edges):
    """Returns the bias value for a given redshift, based on stepwise bias values per redshift bin.

    Parameters
    ----------
    z (float): The redshift value.
    gal_bias_vs_zmean (list or array): Array containing one bias value per redshift bin.
    z_minus (list or array): Array containing the lower edge of each redshift bin.
    z_plus (list or array): Array containing the upper edge of each redshift bin.

    Returns
    -------
    float: Bias value corresponding to the given redshift.

    """
    assert np.all(np.diff(z_edges) > 0), 'z_edges must be sorted in ascending order'
    z_minus = z_edges[:-1]
    z_plus = z_edges[1:]

    # Edge cases for z outside the defined bins
    if z < z_minus[0]:
        return gal_bias_vs_zmean[0]
    if z >= z_plus[-1]:
        return gal_bias_vs_zmean[-1]

    # Find and return the corresponding bias value for z
    for zbin_idx in range(len(z_minus)):
        if z_minus[zbin_idx] <= z < z_plus[zbin_idx]:
            return gal_bias_vs_zmean[zbin_idx]


def build_galaxy_bias_2d_arr(
    gal_bias_vs_zmean,
    zmeans,
    z_edges,
    zbins,
    z_grid,
    bias_model,
    plot_bias=False,
    bias_fit_function=None,
    kwargs_bias_fit_function=None,
):
    """Builds a 2d array of shape (len(z_grid), zbins) containing the bias values for each redshift bin. The bias values
    can be given as a function of z, or as a constant value for each redshift bin. Each weight funcion will

    :param gal_bias_vs_zmean: the values of the bias computed in each bin (usually, in the mean).
    :param zmeans: array of z values for which the bias is given.
    :param zbins: number of redshift bins.
    :param z_grid: the redshift grid on which the bias is evaluated. In general, it does need to be very fine.
    :param bias_model: 'unbiased', 'linint', 'constant' or 'step-wise'.
    :param plot_bias: whether to plot the bias values for the different redshift bins.
    :return: gal_bias_2d_arr: array of shape (len(z_grid), zbins) containing the bias values for each redshift bin.
    """
    if bias_model != 'unbiased':
        # this check can skipped in the unbiased case
        assert len(gal_bias_vs_zmean) == zbins, (
            'gal_bias_vs_zmean must be an array of length zbins'
        )
        assert len(zmeans) == zbins, 'zmeans must be an array of length zbins'

    if bias_model == 'unbiased':
        gal_bias_2d_arr = np.ones((len(z_grid), zbins))

    elif bias_model == 'linint':
        # linear interpolation
        galaxy_bias_func = scipy.interpolate.interp1d(
            zmeans,
            gal_bias_vs_zmean,
            kind='linear',
            fill_value=(gal_bias_vs_zmean[0], gal_bias_vs_zmean[-1]),
            bounds_error=False,
        )
        gal_bias_1d_arr = galaxy_bias_func(z_grid)
        gal_bias_2d_arr = np.repeat(gal_bias_1d_arr[:, np.newaxis], zbins, axis=1)

    elif bias_model == 'constant':
        # this is the *only* case in which the bias is different for each zbin
        gal_bias_2d_arr = np.repeat(
            gal_bias_vs_zmean[np.newaxis, :], len(z_grid), axis=0
        )

    elif bias_model == 'step-wise':
        assert z_edges is not None, 'z_edges must be provided for step-wise bias'
        assert len(z_edges) == zbins + 1, 'z_edges must have length zbins + 1'
        gal_bias_1d_arr = np.array(
            [stepwise_bias(z, gal_bias_vs_zmean, z_edges) for z in z_grid]
        )
        gal_bias_2d_arr = np.repeat(gal_bias_1d_arr[:, np.newaxis], zbins, axis=1)

    elif bias_model == 'polynomial':
        assert bias_fit_function is not None, (
            'bias_fit_function must be provided for polynomial bias'
        )
        gal_bias_1d_arr = bias_fit_function(z_grid, **kwargs_bias_fit_function)
        # this is only to ensure compatibility with wf_ccl function. In reality, the same array is given for each bin
        gal_bias_2d_arr = np.repeat(gal_bias_1d_arr.reshape(1, -1), zbins, axis=0).T

    else:
        raise ValueError(
            'bias_model must be "unbiased", "linint", "constant", "step-wise" or "polynomial"'
        )

    if plot_bias:
        plt.figure()
        plt.title(f'bias_model {bias_model}')
        for zbin_idx in range(zbins):
            plt.plot(z_grid, gal_bias_2d_arr[:, zbin_idx], label=f'zbin {zbin_idx + 1}')
            plt.scatter(
                zmeans[zbin_idx], gal_bias_vs_zmean[zbin_idx], marker='o', color='black'
            )
        plt.legend()
        plt.xlabel('$z$')
        plt.ylabel('$b_i(z)$')
        plt.show()

    assert gal_bias_2d_arr.shape == (len(z_grid), zbins), (
        'gal_bias_2d_arr must have shape (len(z_grid), zbins)'
    )

    return gal_bias_2d_arr


def build_ia_bias_1d_arr(
    z_grid_out, cosmo_ccl, ia_dict, lumin_ratio_2d_arr, output_F_IA_of_z=False
):
    """Computes the intrinsic alignment (IA) bias as a function of redshift.

    This function evaluates the IA bias on a given redshift grid based on the
    cosmology, intrinsic alignment parameters, and an optional luminosity ratio.
    If no luminosity ratio is provided, the bias assumes a constant luminosity
    ratio (and requires `beta_IA = 0`).

    Parameters
    ----------
    z_grid_out : array_like
        The redshift grid on which the IA bias is evaluated. This grid can differ
        from the one used for the luminosity ratio, as interpolation is performed.

    cosmo_ccl : pyccl.Cosmology
        The cosmology object from `pyccl`, which provides the cosmological
        parameters and growth factor.

    ia_dict : dict
        A dictionary containing intrinsic alignment parameters. The required keys are:
        - `Aia`: Amplitude of the IA bias.
        - `eIA`: Redshift dependence of the IA bias.
        - `bIA`: Luminosity dependence of the IA bias.
        - `z_pivot_IA`: Pivot redshift for scaling the IA bias.
        - `CIA`: Normalization constant for the IA bias.

    lumin_ratio_2d_arr : array_like or None
        A 2D array of shape (N, 2) representing the luminosity ratio. The first column
        contains the redshift grid, and the second column contains the luminosity ratio.
        If `None`, the luminosity ratio is assumed to be constant (1), and `beta_IA` must be 0.

    output_F_IA_of_z : bool, optional
        If `True`, the function returns the IA bias along with the computed F_IA(z)
        function. Default is `False`.

    Returns
    -------
    ia_bias : array_like
        The intrinsic alignment bias evaluated on `z_grid_out`.

    F_IA_of_z : array_like, optional
        The computed F_IA(z) function, returned only if `output_F_IA_of_z=True`.

    Raises
    ------
    AssertionError
        If `beta_IA != 0` and no luminosity ratio is provided.
        If the growth factor length does not match the redshift grid length.


    Notes
    -----
    - The IA bias is computed as (notice the negative sign!):
      .. math::
         \\text{IA Bias} = - A_\\text{IA} C_\\text{IA} \\Omega_m \\frac{F_\\text{IA}(z)}{\\text{Growth Factor}}
    - The growth factor is evaluated using the `pyccl.growth_factor` function.

    """
    A_IA = ia_dict['Aia']
    eta_IA = ia_dict['eIA']
    beta_IA = ia_dict['bIA']
    z_pivot_IA = ia_dict['z_pivot_IA']
    C_IA = ia_dict['CIA']

    growth_factor = ccl.growth_factor(cosmo_ccl, a=1 / (1 + z_grid_out))

    if lumin_ratio_2d_arr is None:
        assert beta_IA == 0, 'if no luminosity ratio file is given, beta_IA must be 0'

    lumin_ratio_func = get_luminosity_ratio_interpolator(lumin_ratio_2d_arr)

    assert len(growth_factor) == len(z_grid_out), (
        'growth_factor must have the same length '
        'as z_grid (it must be computed in these '
        'redshifts!)'
    )

    omega_m = cosmo_ccl.cosmo.params.Omega_m
    F_IA_of_z = f_ia(z_grid_out, eta_IA, beta_IA, z_pivot_IA, lumin_ratio_func)
    ia_bias = -1 * A_IA * C_IA * omega_m * F_IA_of_z / growth_factor

    return (ia_bias, F_IA_of_z) if output_F_IA_of_z else ia_bias


def get_luminosity_ratio_interpolator(lumin_ratio_2d_arr):
    """Returns an interpolator function for the luminosity ratio or a default constant function.
    :param lumin_ratio_2d_arr: A 2D numpy array with shape (N, 2) where column 0 is z and column 1 is the ratio.
    :return: Interpolator function for luminosity ratio.
    """
    if lumin_ratio_2d_arr is None:

        def func(z):
            return 1  # Default to constant luminosity ratio

    elif (
        isinstance(lumin_ratio_2d_arr, np.ndarray) and lumin_ratio_2d_arr.shape[1] == 2
    ):
        func = scipy.interpolate.interp1d(
            x=lumin_ratio_2d_arr[:, 0],
            y=lumin_ratio_2d_arr[:, 1],
            kind='linear',
            fill_value='extrapolate',
        )

    else:
        raise ValueError(
            'lumin_ratio_2d_arr must be a 2D numpy array with two columns or None.'
        )

    return func


def _cl_fallback(cosmo, t1, t2, ells, **kw) -> tuple[np.ndarray, bool]:
    try:
        cl = ccl.angular_cl(cosmo, t1, t2, ells, **kw)
        return cl, False
    except CCLError:
        cosmo.cosmo.status_message = ''
        kw = {**kw, 'limber_integration_method': 'spline'}
        cl = ccl.angular_cl(cosmo, t1, t2, ells, **kw)
        return cl, True


def cl_ccl_3d(
    cosmo: ccl.Cosmology, t1: list, t2: list, ells: np.ndarray, cl_ccl_kwargs: dict
) -> np.ndarray:

    failed = []
    is_auto_spectrum = t1 == t2

    nbl = len(ells)
    zbins_a = len(t1)
    zbins_b = len(t2)
    cl_3d = np.zeros((nbl, zbins_a, zbins_b))

    for zi in range(zbins_a):
        zj_start = zi if is_auto_spectrum else 0
        for zj in range(zj_start, zbins_b):
            cl_3d[:, zi, zj], fell_back = _cl_fallback(
                cosmo, t1[zi], t2[zj], ells, **cl_ccl_kwargs
            )
            # record the (zi, zj) pair if the fallback method was used
            if fell_back:
                failed.append((zi, zj))

    # symmetrize for auto-spectra
    if is_auto_spectrum:
        for ell_ix in range(nbl):
            cl_3d[ell_ix, :, :] = sl.symmetrize_2d_array(cl_3d[ell_ix, :, :])

    if failed:
        warnings.warn(
            'CCL angular_cl quad integration failed for at least one (zi, zj) pair. '
            'The fallback method "spline" was used instead.',
            stacklevel=2,
        )
    return cl_3d


def stem(cl_4d, variations_arr, zbins, nbl, percent_tolerance=1):
    # instantiate array of derivatives
    dcl_3d = np.zeros((nbl, zbins, zbins))

    # create copy of the "x" and "y" arrays, because their items could get popped by
    # the stem algorithm
    cl_4d_cpy = cl_4d.copy()
    variations_arr_cpy = variations_arr.copy()

    # TODO is there a way to specify the axis along which to fit, instead of
    # having to loop over i, j, ell?
    for zi in range(zbins):
        for zj in range(zbins):
            for ell in range(nbl):
                # perform linear fit
                angular_coefficient, intercept = np.polyfit(
                    variations_arr_cpy, cl_4d_cpy[:, ell, zi, zj], deg=1
                )
                fitted_y_values = angular_coefficient * variations_arr_cpy + intercept

                # check % difference
                perc_diffs = sl.percent_diff(cl_4d_cpy[:, ell, zi, zj], fitted_y_values)

                # as long as any element has a percent deviation greater than 1%, remove first and last values
                while np.any(np.abs(perc_diffs) > percent_tolerance):
                    # if the condition is satisfied, remove the first and last values
                    cl_4d_cpy = np.delete(cl_4d_cpy, [0, -1], axis=0)
                    variations_arr_cpy = np.delete(variations_arr_cpy, [0, -1])

                    # re-compute the fit on the reduced set
                    angular_coefficient, intercept = np.polyfit(
                        variations_arr_cpy, cl_4d_cpy[:, ell, zi, zj], deg=1
                    )
                    fitted_y_values = (
                        angular_coefficient * variations_arr_cpy + intercept
                    )

                    # test again
                    perc_diffs = sl.percent_diff(
                        cl_4d_cpy[:, ell, zi, zj], fitted_y_values
                    )

                    # breakpoint()
                    # plt.figure()
                    # plt.plot(variations_arr_cpy, fitted_y_values, '--', lw=2)
                    # plt.plot(variations_arr_cpy, cl_4d_cpy[:, ell, zi, zj], marker='o')
                    # plt.xlabel('$\\theta$')

                # store the value of the derivative
                dcl_3d[ell, zi, zj] = angular_coefficient

    return dcl_3d


def shift_nz(
    zgrid_nz,
    nz_original,
    dz_shifts,
    normalize,
    plot_nz=False,
    interpolation_kind='linear',
    bounds_error=False,
    fill_value=0,
    plt_title='',
):
    print('Shifting n(z)')
    zbins = nz_original.shape[1]
    assert len(dz_shifts) == zbins, (
        'dz_shifts must have the same length as the number of zbins'
    )
    assert nz_original.shape[0] == len(zgrid_nz), (
        'nz_original must have the same length as zgrid_nz'
    )
    if not np.all(np.abs(dz_shifts) < 0.1):
        warnings.warn(
            'dz_shifts are quite large (> 0.1); make sure this is intended',
            stacklevel=2,
        )

    colors = cm.rainbow(np.linspace(0, 1, zbins))

    n_of_z_shifted = np.zeros_like(nz_original)
    for zi in range(zbins):
        # not-very-pythonic implementation: create an interpolator for each bin
        n_of_z_func = interp1d(
            zgrid_nz,
            nz_original[:, zi],
            kind=interpolation_kind,
            bounds_error=bounds_error,
            fill_value=fill_value,
        )
        z_grid_nz_shifted = zgrid_nz - dz_shifts[zi]
        # Note: I commented out the clipping here, because it creates artifacts
        # at the edges of the distribution
        # where < 0, set to 0; where > 3, set to 3
        # z_grid_nz_shifted = np.clip(z_grid_nz_shifted, clip_min, clip_max)
        n_of_z_shifted[:, zi] = n_of_z_func(z_grid_nz_shifted)

    if normalize:
        integrals = simps(y=n_of_z_shifted, x=zgrid_nz, axis=0)
        n_of_z_shifted /= integrals[None, :]

    if plot_nz:
        plt.figure()
        for zi in range(zbins):
            plt.plot(zgrid_nz, nz_original[:, zi], ls='-', c=colors[zi])
            plt.plot(zgrid_nz, n_of_z_shifted[:, zi], ls='--', c=colors[zi])

        legend_elements = [
            mlines.Line2D([], [], color='k', linestyle='-', label='Original'),
            mlines.Line2D([], [], color='k', linestyle='--', label='Shifted'),
        ]
        plt.legend(handles=legend_elements)
        plt.xlabel('$z$')
        plt.ylabel('$n_i(z)$')
        plt.title(plt_title)

    return n_of_z_shifted


def get_z_means(zgrid, kernel):
    """Compute the mean of the wf distribution"""
    assert kernel.shape[0] == zgrid.shape[0], (
        'kernel and zgrid must have the same length'
    )
    assert kernel.ndim == 2, 'kernel must be a 2d array'
    z_means = simps(y=kernel * zgrid[:, None], x=zgrid, axis=0) / simps(
        y=kernel, x=zgrid, axis=0
    )
    return z_means


def get_z_effective_isaac(zgrid_nz, n_of_z):
    """Calculate the effective redshift at which to evaluate the bias.

    The effective redshift is defined as the median of the redshift distribution
    considering only the part of the distribution that is at least 10% of its maximum.

    Parameters
    ----------
    z (array-like): Array of redshifts corresponding to the n(z) distribution.
    n_of_z (array-like): The n(z) redshift distribution.

    Returns
    -------
    float: The effective redshift.

    """
    zbins = n_of_z.shape[1]
    effective_z = np.zeros(zbins)

    for zi in range(zbins):
        n_of_zi = n_of_z[:, zi]
        threshold = max(n_of_zi) * 0.1
        effective_z[zi] = np.median(zgrid_nz[n_of_zi > threshold])

    return effective_z
