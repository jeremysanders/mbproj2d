# Copyright (C) 2020 Jeremy Sanders <jeremy@jeremysanders.net>
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation; either
# version 3 of the License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program; if not, write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.

import math
import numpy as N
from scipy.special import hyp2f1
import scipy.interpolate

from .physconstants import kpc_cm
from .par import Par, PriorGaussian, PriorBoundedGaussian
from . import utils


class Radii:
    """Define an equally-spaced set of shells/annuli and project between the two.
    :param rshell_kpc: width of shells/annuli in kpc
    :param num: number of shells/annuli

    """

    def __init__(self, rshell_kpc, num):
        self.num = num
        self.rshell_kpc = rshell_kpc

        self.edges_kpc = N.arange(num + 1) * rshell_kpc
        self.inner_kpc = rin = self.edges_kpc[:-1]
        self.inner_cm = rin * kpc_cm
        self.outer_kpc = rout = self.edges_kpc[1:]
        self.outer_cm = rout * kpc_cm
        self.cent_kpc = 0.5 * (rout + rin)
        self.cent_cm = self.cent_kpc * kpc_cm
        self.cent_logkpc = N.log(self.cent_kpc)
        # if shells are constant density, this is the mass-averaged radius
        self.massav_kpc = 0.75 * utils.diffQuart(rout, rin) / utils.diffCube(rout, rin)
        self.area_kpc2 = math.pi * utils.diffSqr(rout, rin)
        self.vol_kpc3 = (4 / 3 * math.pi) * utils.diffCube(rout, rin)

        # matrix to convert from emissivity (per kpc3) to surface
        # brightness (per kpc2). projectionVolumeMatrix produces a
        # matrix which gives the total counts per annulus, so we want
        # to divide by the annulus area.
        self.proj_matrix = (
                utils.projectionVolumeMatrix(self.edges_kpc) / self.area_kpc2[:, N.newaxis])

    def project(self, emissivity_pkpc3):
        """Project from emissivity profile to surface brightness (per kpc2)."""
        return self.proj_matrix.dot(emissivity_pkpc3).astype(N.float32)


class ProfileBase:
    def __init__(self, name, pars):
        self.name = name

    def compute(self, pars, radii):
        """Compute profile at centres of bins, given edges."""
        return N.zeros(radii.num)

    def prior(self, pars):
        """Return any prior associated with this profile."""
        return 0


class ProfileSum(ProfileBase):
    """Add one or more profiles to make a total profile."""

    def __init__(self, name, pars, subprofiles):
        ProfileBase.__init__(self, name, pars)
        self.subprofs = subprofiles

    def compute(self, pars, radii):
        compprofs = []
        for prof in self.subprofs:
            compprofs.append(prof.compute(pars, radii))
        total = N.sum(compprofs, axis=0)
        return total

    def prior(self, pars):
        return sum((prof.prior(pars) for prof in self.subprofs))


class ProfileFlat(ProfileBase):
    """Constant value profile."""

    def __init__(self, name, pars, defval=0., log=False, minval=-N.inf, maxval=N.inf):
        ProfileBase.__init__(self, name, pars)
        pars[name] = Par(defval, minval=minval, maxval=maxval)
        self.log = log

    def compute(self, pars, radii):
        v = pars[self.name].v
        if self.log:
            v = math.exp(v)
        return N.full(radii.num, v)


class ProfileBinned(ProfileBase):
    """Profile made up of constant values between particular radial edges.

    Outside the edges the value of the nearest bin is used. For a density
    this gives too much emission at large radii, so it is better to use
    ProfileInterpol with log=True and extrapolate=True instead.

    :param rbin_edges_kpc: array of bin edges, kpc
    :param defval: default value
    :param log: where to apply exp to output.
    """

    def __init__(self, name, pars, rbin_edges_kpc, defval=0., log=False):

        ProfileBase.__init__(self, name, pars)
        for i in range(len(rbin_edges_kpc) - 1):
            pars['%s_%03i' % (name, i)] = Par(defval)
        self.rbin_edges_kpc = rbin_edges_kpc
        self.log = log

    def compute(self, pars, radii):
        pvals = N.array([
            pars['%s_%03i' % (self.name, i)].v
            for i in range(len(self.rbin_edges_kpc) - 1)
        ])
        if self.log:
            pvals = N.exp(pvals)
        idx = N.searchsorted(self.rbin_edges_kpc[1:], radii.cent_kpc)
        # use nearest bin for values outside range
        idx = N.clip(idx, 0, len(pvals) - 1)

        # lookup bin for value
        return pvals[idx]


class ProfileInterpol(ProfileBase):
    """Create interpolated profile between fixed values

    :param rcent_kpc: where to interpolate between in kpc (sorted)
    :param defval: initial parameter values
    :param log: log profile
    :param extrapolate: extrapolate profile beyond endpoints (otherwise constant)
    :param mode: interpolation type ('linear', 'cubic', 'quadratic'...)
    """

    def __init__(self, name, pars, rcent_kpc, defval=0., log=False, extrapolate=False, mode='linear'):

        ProfileBase.__init__(self, name, pars)
        for i in range(len(rcent_kpc)):
            pars['%s_%03i' % (name, i)] = Par(defval)
        self.rcent_logkpc = N.log(rcent_kpc)
        self.log = log
        self.extrapolate = extrapolate
        self.mode = mode

    def compute(self, pars, radii):
        pvals = N.array([
            pars['%s_%03i' % (self.name, i)].v
            for i in range(len(self.rcent_logkpc))
        ])
        if self.mode == 'linear' and not self.extrapolate:
            vals = N.interp(radii.cent_logkpc, self.rcent_logkpc, pvals)
        else:
            f = scipy.interpolate.interp1d(
                self.rcent_logkpc, pvals, assume_sorted=True,
                kind=self.mode, bounds_error=False,
                fill_value='extrapolate' if self.extrapolate else (pvals[0], pvals[-1]))
            vals = f(radii.cent_logkpc)

        if self.log:
            vals = N.exp(vals)
        return vals


def _betaprof(rin_kpc, rout_kpc, n0, beta, rc_kpc):
    """Return beta function density profile

    Calculates average density in each shell.
    """

    # this is the average density in each shell
    # i.e.
    # Integrate[n0*(1 + (r/rc)^2)^(-3*beta/2)*4*Pi*r^2, r]
    # between r1 and r2
    def intfn(r_kpc):
        return (
                4 / 3 * n0 * math.pi * r_kpc ** 3 *
                hyp2f1(3 / 2, 3 / 2 * beta, 5 / 2, -(r_kpc / rc_kpc) ** 2)
        )

    nav = (intfn(rout_kpc) - intfn(rin_kpc)) / (
            4 / 3 * math.pi * utils.diffCube(rout_kpc, rin_kpc))
    return nav


class ProfileBeta(ProfileBase):
    """Beta model.

    Parameterised by:
    logn0: log_e of n0
    beta: beta value
    logrc: log_e of rc_kpc.
    """

    def __init__(self, name, pars):
        ProfileBase.__init__(self, name, pars)
        pars['%s_logn0' % name] = Par(math.log(1e-3), minval=-14., maxval=5.)
        pars['%s_beta' % name] = Par(2 / 3, minval=0., maxval=4.)
        pars['%s_logrc' % name] = Par(math.log(300), minval=-2, maxval=8.5)

    def compute(self, pars, radii):
        n0 = math.exp(pars['%s_logn0' % self.name].v)
        beta = pars['%s_beta' % self.name].v
        rc_kpc = math.exp(pars['%s_logrc' % self.name].v)

        prof = _betaprof(
            radii.inner_kpc, radii.outer_kpc,
            n0, beta, rc_kpc)
        return prof


class ProfileGNFWDensity(ProfileBase):
    """Density model following the formalism of Eq.A1 in Nagai+07,
       which is more flexible than S&A+07"""

    def __init__(self, name, pars):
        super().__init__(name, pars)
        pars['%s_logn0' % name] = Par(math.log(1e-3), minval=-14, maxval=5., soft=True)
        pars['%s_alpha' % name] = Par(2, minval=.5, maxval=4., soft=True)
        pars['%s_beta' % name] = Par(4, minval=0.2, maxval=10., soft=True)
        pars['%s_gamma' % name] = Par(4, minval=0, maxval=3., soft=True)
        pars['%s_logrs' % name] = Par(math.log(1000), minval=0., maxval=8., soft=True)

    @staticmethod
    def _gnfw(r, n0, alpha, beta, gamma, rs):
        x = r / rs
        return n0 / (x ** gamma * (1 + x ** alpha) ** ((beta - gamma) / alpha))

    @staticmethod
    def _intf_gnfw(r_kpc, n0, alpha, beta, gamma, rs_kpc):
        """Spherical integral \int 4/3 pi f(r) r^2 dr, where f(r) is gNFW"""
        x = r_kpc / rs_kpc
        cmp1 = 4 * math.pi * r_kpc ** 3 * n0
        cmp2 = x ** -gamma / (3 - gamma) * hyp2f1((3 - gamma) / alpha,
                                                  (beta - gamma) / alpha,
                                                  (alpha - gamma + 3) / alpha,
                                                  -x ** alpha)
        return cmp1 * cmp2

    def _gnfwprof(self, rin_kpc, rout_kpc, n0, alpha, beta, gamma, rs):
        """Averaged value n in a shell from rin_kpc to rout_kpc"""
        rin_kpc = N.where(rin_kpc <= 0, 1e-10, rin_kpc)  # in case the first element is zero
        vol_shell = 4 / 3 * math.pi * utils.diffCube(rout_kpc, rin_kpc)
        nav = (self._intf_gnfw(rout_kpc, n0, alpha, beta, gamma, rs) -
               self._intf_gnfw(rin_kpc, n0, alpha, beta, gamma, rs)) / vol_shell
        return nav

    def compute(self, pars, radii):
        n0 = math.exp(pars['%s_logn0' % self.name].v)
        alpha = pars['%s_alpha' % self.name].v
        beta = pars['%s_beta' % self.name].v
        gamma = pars['%s_gamma' % self.name].v
        rs_kpc = math.exp(pars['%s_logrs' % self.name].v)

        prof = self._gnfwprof(radii.inner_kpc, radii.outer_kpc,
                              n0, alpha, beta, gamma, rs_kpc)
        return prof


class ProfileGNFWPressure(ProfileGNFWDensity):
    """Pressure profile with Nagai+07 formalism, and is used in UPP (Arnaud+10)"""

    def __init__(self, name, pars):
        ProfileBase.__init__(self, name, pars)
        pars['%s_logp0' % name] = Par(math.log(1e-3), minval=-14, maxval=5., soft=True)
        pars['%s_alpha' % name] = Par(1, minval=.5, maxval=2., soft=True)
        pars['%s_beta' % name] = Par(math.log(5), minval=0., maxval=2., soft=True, xform="exp")
        pars['%s_gamma' % name] = Par(math.log(0.1), minval=-10, maxval=0., soft=True, xform='exp')
        pars['%s_logrs' % name] = Par(math.log(1000), minval=0., maxval=8., soft=True)

    def compute(self, pars, radii):
        p0 = math.exp(pars['%s_logp0' % self.name].v)
        alpha = pars['%s_alpha' % self.name].v
        beta = pars['%s_beta' % self.name].v
        gamma = pars['%s_gamma' % self.name].v
        rs_kpc = math.exp(pars['%s_logrs' % self.name].v)

        prof = self._gnfwprof(radii.inner_kpc, radii.outer_kpc,
                              p0, alpha, beta, gamma, rs_kpc)
        return prof

    def compute_derivative(self, pars, radii):
        p0 = math.exp(pars['%s_logp0' % self.name].v)
        alpha = pars['%s_alpha' % self.name].v
        beta = pars['%s_beta' % self.name].v
        gamma = pars['%s_gamma' % self.name].v
        rs_kpc = math.exp(pars['%s_logrs' % self.name].v)

        x = radii.cent_kpc / rs_kpc
        cmpt1 = x ** (-1 - gamma)
        cmpt2 = (x ** alpha + 1) ** (-(alpha + beta - gamma) / alpha)
        cmpt3 = beta * x ** alpha + gamma

        dp_over_dr = -p0 * cmpt1 * cmpt2 * cmpt3
        dp_over_dr_kevpcm4 = dp_over_dr / (rs_kpc * kpc_cm)

        return dp_over_dr_kevpcm4


class ProfileBetaBasis(ProfileBase):
    """Sum of many beta models with fixed core radii and beta values.

    There is one component for every combination of core radius and beta
    value. Only their normalisations are parameters. For example:

      ProfileBetaBasis('ne', pars, N.geomspace(50, 1000, 6), N.linspace(0.6, 3, 6))

    The squares of the components are added up, as in ProfileVikhDensity
    and pyproffit (Eckert+20). A single component is the same as ProfileBeta.

    Parameterised by:
    logn0_RR_BB: log_e of n0 for core radius rc_kpc[RR] and beta[BB]

    :param rc_kpc: core radii in kpc
    :param beta: beta values
    """

    def __init__(self, name, pars, rc_kpc, beta):
        ProfileBase.__init__(self, name, pars)
        # (parameter name, core radius, beta value) of each component
        self.cmpts = [
            ('%s_logn0_%02i_%02i' % (name, i, j), rc, b)
            for i, rc in enumerate(rc_kpc)
            for j, b in enumerate(beta)
        ]
        self.shapes_sqd = {}  # squares of components with n0=1, indexed by edges of radii
        for key, _, _ in self.cmpts:
            # total density in the centre is 1e-3 by default
            pars[key] = Par(
                math.log(1e-3 / math.sqrt(len(self.cmpts))), minval=-20., maxval=5., soft=True)

    def compute(self, pars, radii):
        n0 = N.exp([pars[key].v for key, _, _ in self.cmpts])

        # only calculate components once for each set of radii
        edges = radii.edges_kpc.tobytes()
        if edges not in self.shapes_sqd:
            self.shapes_sqd[edges] = N.array([
                _betaprof(radii.inner_kpc, radii.outer_kpc, 1., b, rc) ** 2
                for _, rc, b in self.cmpts
            ])

        return N.sqrt((n0 ** 2).dot(self.shapes_sqd[edges]))


class ProfileBetaFloor(ProfileBase):
    """Beta model which goes from a central value to a constant floor.

    This is intended for metallicity profiles with a central peak:

      floor + (centre-floor) * (1 + (r/rc)^2)^(-3*beta/2)

    Parameterised by:
    centre: value at r=0 (may be below floor for a central drop)
    beta: beta value (frozen by default)
    logrc: log_e of rc_kpc
    floor: value at large radii
    """

    def __init__(self, name, pars):
        ProfileBase.__init__(self, name, pars)
        pars['%s_centre' % name] = Par(1., minval=0., maxval=5., soft=True)
        pars['%s_beta' % name] = Par(2 / 3, minval=0.2, maxval=2., frozen=True, soft=True)
        pars['%s_logrc' % name] = Par(math.log(100), minval=2.5, maxval=7.5, soft=True)
        pars['%s_floor' % name] = Par(0.3, minval=0., maxval=5., soft=True)

    def compute(self, pars, radii):
        centre = pars['%s_centre' % self.name].v
        beta = pars['%s_beta' % self.name].v
        rc_kpc = math.exp(pars['%s_logrc' % self.name].v)
        floor = pars['%s_floor' % self.name].v

        # 1 in the centre and 0 at large radii (clip avoids rounding errors)
        shape = _betaprof(radii.inner_kpc, radii.outer_kpc, 1., beta, rc_kpc)
        shape = N.clip(shape, 0, 1)
        return floor + (centre - floor) * shape


class ProfileVikhDensity(ProfileBase):
    """Density model from Vikhlinin+06, Eqn 3.

    Modes:
    'double': all components
    'single': only first component
    'betacore': only first two terms of 1st cmpt (beta, with powerlaw core)

    Densities and radii are are log base 10
    """

    def __init__(self, name, pars, mode='double'):
        ProfileBase.__init__(self, name, pars)
        self.mode = mode

        pars['%s_logn0_1' % name] = Par(math.log(1e-3), minval=-14., maxval=5., soft=True)
        pars['%s_beta_1' % name] = Par(2 / 3., prior=PriorBoundedGaussian(2 / 3, 0.3, minval=0.2))
        pars['%s_logrc_1' % name] = Par(math.log(300), prior=PriorGaussian(math.log(100), 1))
        # pars['%s_alpha' % name] = Par(0., minval=-1, maxval=2.)
        pars['%s_alpha' % name] = Par(0.1, prior=PriorGaussian(0, 1))

        if mode in {'single', 'double'}:
            # pars['%s_epsilon' % name] = Par(3., minval=0., maxval=5.)
            pars['%s_epsilon' % name] = Par(0., prior=PriorGaussian(0, 1))
            pars['%s_gamma' % name] = Par(3., minval=0., maxval=10, frozen=True, soft=True)
            pars['%s_logr_s' % name] = Par(math.log(500), prior=PriorGaussian(math.log(500), 0.5))

        if mode == 'double':
            pars['%s_logn0_2' % name] = Par(math.log(0.1), minval=-14., maxval=5., soft=True)
            pars['%s_beta_2' % name] = Par(0.5, minval=0., maxval=4., soft=True)
            pars['%s_logrc_2' % name] = Par(math.log(50), minval=-2, maxval=8.5, soft=True)

    def compute(self, pars, radii):
        n0_1 = math.exp(pars['%s_logn0_1' % self.name].v)
        beta_1 = pars['%s_beta_1' % self.name].v
        rc_1 = math.exp(pars['%s_logrc_1' % self.name].v)
        alpha = pars['%s_alpha' % self.name].v

        r = radii.cent_kpc
        retn_sqd = (
                n0_1 ** 2 *
                (r / rc_1) ** (-alpha) / (
                        (1 + r ** 2 / rc_1 ** 2) ** (3 * beta_1 - 0.5 * alpha))
        )

        if self.mode in ('single', 'double'):
            r_s = math.exp(pars['%s_logr_s' % self.name].v)
            epsilon = pars['%s_epsilon' % self.name].v
            gamma = pars['%s_gamma' % self.name].v

            retn_sqd /= (1 + (r / r_s) ** gamma) ** (epsilon / gamma)

        if self.mode == 'double':
            n0_2 = math.exp(pars['%s_logn0_2' % self.name].v)
            rc_2 = math.exp(pars['%s_logrc_2' % self.name].v)
            beta_2 = pars['%s_beta_2' % self.name].v

            retn_sqd += n0_2 ** 2 / (1 + r ** 2 / rc_2 ** 2) ** (3 * beta_2)

        ne = N.sqrt(retn_sqd)
        return ne


class ProfileMcDonaldT(ProfileBase):
    """Temperature model from McDonald+14, equation 1

    Log values are are log_e
    """

    def __init__(self, name, pars):
        ProfileBase.__init__(self, name, pars)

        pars['%s_logT0' % name] = Par(1, minval=-2.3, maxval=4)
        pars['%s_logTmin' % name] = Par(1.2, minval=-2.3, maxval=4)
        pars['%s_logrc' % name] = Par(5.3, minval=-2.3, maxval=8.5)
        pars['%s_logrt' % name] = Par(6.2, minval=0, maxval=8.5)
        pars['%s_acool' % name] = Par(2., minval=0, maxval=8.5)
        pars['%s_a' % name] = Par(0., minval=-4, maxval=4.)
        pars['%s_b' % name] = Par(1., minval=0.001, maxval=4.)
        pars['%s_c' % name] = Par(1., minval=0, maxval=4.)

    def compute(self, pars, radii):
        n = self.name
        T0 = math.exp(pars['%s_logT0' % n].v)
        Tmin = math.exp(pars['%s_logTmin' % n].v)
        rc = math.exp(pars['%s_logrc' % n].v)
        rt = math.exp(pars['%s_logrt' % n].v)
        acool = pars['%s_acool' % n].v
        a = pars['%s_a' % n].v
        b = pars['%s_b' % n].v
        c = pars['%s_c' % n].v

        x = radii.cent_kpc
        x_rc = x * (1 / rc)
        x_rt = x * (1 / rt)

        T = (
                T0
                * (x_rc ** acool + (Tmin / T0))
                / (1 + x_rc ** acool)
                * x_rt ** -a
                / (1 + x_rt ** b) ** (c / b)
        )

        return T
