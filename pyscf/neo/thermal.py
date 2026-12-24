#!/usr/bin/env python

'''
Thermal constrained nuclear-electronic orbital density functional theory

The nuclear energy is augmented by sum_a G(q_a), where q_a are the
eigenvalues of the nuclear covariance Q = <(r-R)(r-R)^T> and
G(q) = F^H_beta(q) - 1/(8mq) is the fixed-centroid harmonic functional
with the Weizsaecker kinetic energy removed. T = 0 recovers CNEO.
'''

import numpy
import scipy.optimize
from pyscf.data import nist
from pyscf.lib import logger
from pyscf.neo import cdft

_SERIES_THRESHOLD = 1e-3
_DERIV_SERIES_THRESHOLD = 1e-2
_DEGENERATE_THRESHOLD = 1e-5
_BASIS_RATIO_MIN = 1.5


def _y_of_s(s):
    '''y = (z coth z - 1) / z^2 with s = z^2'''
    if abs(s) < _SERIES_THRESHOLD:
        return 1./3 - s/45 + 2*s**2/945 - s**3/4725
    if s > 0:
        z = numpy.sqrt(s)
        return (z / numpy.tanh(z) - 1) / s
    t = numpy.sqrt(-s)
    return (1 - t / numpy.tan(t)) / t**2

def _dy_ds(s):
    if abs(s) < _DERIV_SERIES_THRESHOLD:
        return -1./45 + 4*s/945 - 3*s**2/4725 + 8*s**3/93555
    if s > 0:
        z = numpy.sqrt(s)
        e = numpy.exp(-2*z)
        coth = (1 + e) / (1 - e)
        c = z * coth
        dc = coth / (2*z) - 2 * e / (1 - e)**2
    else:
        t = numpy.sqrt(-s)
        cot = 1 / numpy.tan(t)
        c = t * cot
        dc = -cot / (2*t) + 0.5 / numpy.sin(t)**2
    return dc / s - (c - 1) / s**2

def _log_sinhz_over_z(s):
    if abs(s) < _SERIES_THRESHOLD:
        return s/6 - s**2/180 + s**3/2835
    if s > 0:
        z = numpy.sqrt(s)
        return z + numpy.log1p(-numpy.exp(-2*z)) - numpy.log(2*z)
    t = numpy.sqrt(-s)
    return numpy.log(numpy.sin(t) / t)

def _s_of_y(y):
    '''Invert y(s) for s in (-pi^2, inf)'''
    if y <= 0:
        raise ValueError(f'Dimensionless variance must be positive, got {y}')
    if abs(y - 1./3) < 1e-12:
        return 0.
    kw = dict(xtol=1e-15, rtol=4*numpy.finfo(float).eps, maxiter=500)
    if y < 1./3:
        z = scipy.optimize.brentq(lambda z: _y_of_s(z*z) - y, 0., 1./y, **kw)
        return z * z
    # y ~ 1 / (pi (pi - t)) near t = pi
    delta = min(0.5, 0.5 / (numpy.pi * y))
    t = scipy.optimize.brentq(lambda t: _y_of_s(-t*t) - y, 0., numpy.pi - delta, **kw)
    return -t * t

def harmonic_reference(q, beta, mass):
    '''Return s = z^2, G(q) and g(q) = dG/dq for a variance q'''
    y = 4 * mass * q / beta
    s = _s_of_y(y)
    fh = (_log_sinhz_over_z(s) - 0.5 * s * y) / beta
    G = fh - 1. / (8 * mass * q)
    g = 1. / (8 * mass * q**2) - 2 * mass * s / beta**2
    return s, G, g

def harmonic_reference_hess(q, beta, mass):
    '''d^2G/dq^2'''
    s = _s_of_y(4 * mass * q / beta)
    return -1. / (4 * mass * q**3) - 8 * mass**2 / (beta**3 * _dy_ds(s))

def thermal_correction(Q, beta, mass):
    '''Thermal energy and restraint matrix dE/dQ for one quantum nucleus'''
    q, o = numpy.linalg.eigh(0.5 * (Q + Q.T))
    s, G, g = numpy.array([harmonic_reference(qi, beta, mass) for qi in q]).T
    return G.sum(), (o * g) @ o.T, q, s

def thermal_kernel(Q, beta, mass):
    '''Derivative of gmat = o diag(g(q)) o^T with respect to Q:
    d gmat = o [gamma * (o^T dQ o)] o^T'''
    q, o = numpy.linalg.eigh(0.5 * (Q + Q.T))
    g = numpy.array([harmonic_reference(qi, beta, mass)[2] for qi in q])
    gp = numpy.array([harmonic_reference_hess(qi, beta, mass) for qi in q])
    gamma = numpy.diag(gp)
    for i in range(3):
        for j in range(i):
            dq = q[i] - q[j]
            if abs(dq) > _DEGENERATE_THRESHOLD * max(abs(q[i]), abs(q[j])):
                gamma[i,j] = gamma[j,i] = (g[i] - g[j]) / dq
            else:
                gamma[i,j] = gamma[j,i] = 0.5 * (gp[i] + gp[j])
    return o, gamma

def _langevin(z):
    if z < _SERIES_THRESHOLD:
        return z/3 - z**3/45
    return 1 / numpy.tanh(z) - 1 / z

def thermal_scale_basis(basis, temperature, mass, r_min=_BASIS_RATIO_MIN):
    '''Scale nuclear basis exponents to temperature.

    Each exponent alpha is mapped to the fixed-centroid width of its harmonic
    oscillator, alpha / L(beta alpha / m), going from the tightest exponent
    of each angular momentum down, with the ratio of adjacent exponents kept
    >= min(r_min, original ratio). r_min = 1 scales every primitive
    independently; a large r_min scales each angular momentum uniformly by
    the factor of its tightest exponent.

    At high T, alpha / L(beta alpha / m) -> 3 m kB T for every alpha below
    3 m kB T, so independently scaled exponents collapse onto each other and
    the basis becomes linearly dependent. Two normalized Gaussians of the same
    l with exponent ratio r overlap by (2 sqrt(r) / (1 + r))^(l + 3/2), so the
    ratio floor bounds cond(S) independently of T. Functions of different l
    on one center are orthogonal, so each l is treated separately.

    HF (H quantum, B3LYP5/cc-pVDZ, PB4-D): energy relative to the smallest
    r_min that runs (uHa) / cond(S)

        T (K)   r_min = 1     1.2          1.5          2.0          inf
        300     0 / 2.3e3     0 / 2.3e3    0.1 / 2.3e3  10 / 1.1e3   15 / 4.4e2
        1000    0 / 5.7e5     0 / 2.8e5    1.7 / 1.4e4  27 / 1.1e3   37 / 4.4e2
        4000    0 / 4.7e11    0 / 1.8e6    0.6 / 1.6e4  7.7 / 1.1e3  9.7 / 4.4e2
        16000   S singular    0 / 1.8e6    0.0 / 1.6e4  0.2 / 1.1e3  0.2 / 4.4e2

    r_min = 1.5 stays within 2 uHa of independent scaling with cond(S) <= 2e4.
    '''
    if not temperature:
        return basis
    beta = nist.HARTREE2J / (nist.BOLTZMANN * temperature)
    exps = {}
    for shell in basis:
        k = 2 if isinstance(shell[1], int) else 1
        exps.setdefault(shell[0], set()).update(p[0] for p in shell[k:])
    new = {}
    for l, es in exps.items():
        prev = None
        for e in sorted(es, reverse=True):
            a = e / _langevin(beta * e / mass)
            if prev is not None:
                a = min(a, prev[1] / min(r_min, prev[0] / e))
            new[l, e] = prev = (e, a)
    out = []
    for shell in basis:
        k = 2 if isinstance(shell[1], int) else 1
        out.append(list(shell[:k]) + [[new[shell[0], p[0]][1]] + list(p[1:])
                                      for p in shell[k:]])
    return out

def _check_temperature(temperature):
    if temperature is None or temperature < 0:
        raise ValueError(f'ThermalCDFT temperature must be >= 0 K, got {temperature}')

def _alpha_max(mol):
    return max(mol.bas_exp(i).max() for i in range(mol.nbas))

def _covariance(comp, dm):
    '''Nuclear occupation and covariance matrix Q'''
    dm = numpy.asarray(dm)
    nocc = numpy.einsum('ij,ji->', dm, comp.get_ovlp()).real
    Q = numpy.einsum('abij,ji->ab', comp.int1e_rr, dm).real / nocc
    return nocc, Q


class ThermalCDFT(cdft.CDFT):
    '''Thermal CNEO-DFT at temperature (K) >= 0

    By default (thermal_basis=True) the nuclear basis exponents are scaled
    to temperature by :func:`thermal_scale_basis`, which is independent of
    geometry, so gradients and Hessians are exact.

    Examples::

    >>> from pyscf import neo
    >>> mol = neo.M(atom='H 0 0 0; F 0 0 0.92', basis='ccpvdz',
    ...             nuc_basis='pb4d', quantum_nuc=[0])
    >>> mf = neo.ThermalCDFT(mol, xc='b3lyp5', temperature=300)
    >>> mf.scf()
    '''

    _keys = {'temperature', 'thermal_basis'}

    def __init__(self, mol, *args, temperature=300., thermal_basis=True, **kwargs):
        _check_temperature(temperature)
        if (thermal_basis and temperature
                and mol.nuclear_basis_temperature != temperature):
            mol = mol.copy().set_nuclear_basis_temperature_(temperature)
        super().__init__(mol, *args, **kwargs)
        self.temperature = temperature
        self.thermal_basis = thermal_basis
        self._setup_second_moment_matrices()

    @property
    def beta(self):
        _check_temperature(self.temperature)
        if self.temperature == 0:
            return numpy.inf
        return nist.HARTREE2J / (nist.BOLTZMANN * self.temperature)

    def _setup_second_moment_matrices(self):
        for t, comp in self.components.items():
            if t.startswith('n'):
                with comp.mol.with_common_origin(comp.nuclear_expect_position):
                    rr = comp.mol.intor_symmetric('int1e_rr', comp=9)
                comp.int1e_rr = rr.reshape(3, 3, *rr.shape[1:])

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        logger.info(self, 'Thermal CNEO temperature = %g K', self.temperature)
        logger.info(self, 'Nuclear basis temperature (K) = %s',
                    self.mol.nuclear_basis_temperature)
        self.check_nuclear_basis()
        return self

    def check_nuclear_basis(self):
        '''Warn if a nuclear basis cannot resolve the free fixed-centroid width'''
        beta = self.beta
        if not numpy.isfinite(beta) or self.mol.nuclear_basis_temperature:
            return True
        ok = True
        for t, comp in self.components.items():
            if not t.startswith('n'):
                continue
            alpha_max = _alpha_max(comp.mol)
            q_free = beta / (12 * comp.mass)
            if 1. / (4 * alpha_max) > q_free:
                ok = False
                ia = comp.mol.atom_index
                logger.warn(self, 'Nuclear basis of %s(%d) is too diffuse for %g K '
                            '(tightest exponent %.4g < %.4g). Use '
                            'thermal_basis=True or a tighter nuclear basis.',
                            self.mol.atom_symbol(ia), ia, self.temperature,
                            alpha_max, 1. / (4 * q_free))
        return ok

    def get_thermal(self, dm=None):
        '''Thermal energy and nuclear Fock contributions'''
        if dm is None: dm = self.make_rdm1()
        e_thermal = 0.
        v_thermal = {}
        beta = self.beta
        if not numpy.isfinite(beta):
            return e_thermal, v_thermal
        for t, comp in self.components.items():
            if not t.startswith('n'):
                continue
            nocc, Q = _covariance(comp, dm[t])
            e, gmat, q, s = thermal_correction(Q, beta, comp.mass)
            e_thermal += nocc * e
            v_thermal[t] = numpy.einsum('ab,abij->ij', gmat, comp.int1e_rr)
            logger.debug(self, 'Thermal n%d: q %s z^2 %s E %.10g',
                         comp.mol.atom_index, q, s, e)
        return e_thermal, v_thermal

    def get_fock(self, h1e=None, s1e=None, vhf=None, dm=None, *args, **kwargs):
        if h1e is None: h1e = self.get_hcore()
        if dm is None: dm = self.make_rdm1()
        v_thermal = self.get_thermal(dm)[1]
        if v_thermal:
            # Added before the position constraint is solved
            h1e = dict(h1e)
            for t, v in v_thermal.items():
                h1e[t] = h1e[t] + v
        return super().get_fock(h1e, s1e, vhf, dm, *args, **kwargs)

    def energy_tot(self, dm=None, h1e=None, vhf=None):
        if dm is None: dm = self.make_rdm1()
        e_tot = super().energy_tot(dm, h1e, vhf)
        e_thermal = self.get_thermal(dm)[0]
        self.scf_summary['thermal'] = e_thermal
        return e_tot + e_thermal

    def reset(self, mol=None):
        super().reset(mol=mol)
        self._setup_second_moment_matrices()
        return self

    def gen_response(self, mo_coeff=None, mo_occ=None, hermi=0, max_memory=None,
                     **kwargs):
        '''CNEO response plus the thermal kernel of the quantum nuclei'''
        vresp = super().gen_response(mo_coeff, mo_occ, hermi=hermi,
                                     max_memory=max_memory, **kwargs)
        beta = self.beta
        if not numpy.isfinite(beta):
            return vresp
        if mo_coeff is None or mo_occ is None:
            dm = self.make_rdm1()
        else:
            dm = self.make_rdm1(mo_coeff, mo_occ)
        kernels = {}
        for t, comp in self.components.items():
            if t.startswith('n'):
                nocc, Q = _covariance(comp, dm[t])
                kernels[t] = (comp.int1e_rr, nocc) + thermal_kernel(Q, beta, comp.mass)

        def vind(dm1):
            v1 = vresp(dm1)
            for t, (rr, nocc, o, gamma) in kernels.items():
                if t not in dm1:
                    continue
                d1 = numpy.asarray(dm1[t])
                shape = d1.shape
                d1 = d1.reshape(-1, *shape[-2:])
                dq = numpy.einsum('abij,nji->nab', rr, d1) / nocc
                dq = 0.5 * (dq + dq.transpose(0,2,1))
                dg = numpy.einsum('ai,nab,bj->nij', o, dq, o) * gamma
                dg = numpy.einsum('ai,nij,bj->nab', o, dg, o)
                v1[t] = v1[t] + numpy.einsum('nab,abij->nij', dg, rr).reshape(shape)
            return v1
        return vind

    def TDDirect(self, *args, **kwargs):
        return _thermal_td_class('CTDDirect')(self, *args, **kwargs)

    def TDDFT(self, *args, **kwargs):
        return _thermal_td_class('CTDDFT')(self, *args, **kwargs)

    def to_gpu(self):
        raise NotImplementedError

TCDFT = ThermalCDFT


_TD_CLASSES = {}

def _thermal_td_class(name):
    '''CNEO-TDDFT class whose excited-state gradients are disabled at T > 0'''
    if name not in _TD_CLASSES:
        from pyscf.neo import ctddft
        base = getattr(ctddft, name)

        def Gradients(self):
            if numpy.isfinite(self._scf.beta):
                raise NotImplementedError('ThermalCDFT excited-state gradients')
            return base.Gradients(self)
        _TD_CLASSES[name] = type('Thermal' + name, (base,), {'Gradients': Gradients})
    return _TD_CLASSES[name]
