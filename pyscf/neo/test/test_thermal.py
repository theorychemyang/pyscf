#!/usr/bin/env python

import unittest
import numpy
from pyscf import neo, lib

HCN = [('H', 0.), ('C', 1.0754), ('N', 2.2223)]

def setUpModule():
    global mol
    mol = neo.M(atom='H 0 0 0; F 0 0 0.92', basis='ccpvdz', quantum_nuc=[0],
                verbose=0)

def tearDownModule():
    global mol
    del mol

class KnownValues(unittest.TestCase):
    def test_zero_temperature(self):
        e_cneo = neo.CDFT(mol, xc='b3lyp5').kernel()
        e_t0 = neo.ThermalCDFT(mol, xc='b3lyp5', temperature=0).kernel()
        self.assertAlmostEqual(e_t0, e_cneo, 10)

    def test_grad_zero_temperature(self):
        for quantum_nuc, ref in (([0], 0.0051328678351677814),
                                 ([0,1], 0.004304132955144091)):
            m = neo.M(atom='H 0 0 0; F 0 0 0.94', basis='ccpvdz',
                      quantum_nuc=quantum_nuc, verbose=0)
            g_cneo = neo.CDFT(m, xc='b3lyp5').run().Gradients().kernel()
            mf = neo.ThermalCDFT(m, xc='b3lyp5', temperature=0).run()
            g = mf.Gradients().kernel()
            self.assertAlmostEqual(abs(g - g_cneo).max(), 0, 10)
            self.assertAlmostEqual(g[0,-1], ref, 6)

    def _check_grad_fd(self, mf, places=5):
        de = mf.run().nuc_grad_method().kernel()
        mfs = mf.as_scanner()
        for ia in range(len(HCN)):
            geom = []
            for d in (-0.001, 0.001):
                geom.append('; '.join(f'{s} 0 0 {z + (d if i == ia else 0)}'
                                      for i, (s, z) in enumerate(HCN)))
            e1, e2 = mfs(geom[0]), mfs(geom[1])
            self.assertAlmostEqual(de[ia,2], (e2-e1)/0.002*lib.param.BOHR, places)

    def _hcn(self, quantum_nuc=[0], **kwargs):
        return neo.M(atom='; '.join(f'{s} 0 0 {z}' for s, z in HCN),
                     basis='ccpvdz', quantum_nuc=quantum_nuc, verbose=0, **kwargs)

    def test_grad_fd(self):
        mf = neo.ThermalCDFT(self._hcn(), xc='b3lyp5', temperature=300)
        mf.components['e'].grids.level = 5
        self._check_grad_fd(mf)

    def test_grad_fd_high_temperature(self):
        mf = neo.ThermalCDFT(self._hcn(), xc='b3lyp5', temperature=4000)
        mf.components['e'].grids.level = 5
        self._check_grad_fd(mf)

    def test_neo_grad_fd(self):
        mf = neo.ThermalCDFT(self._hcn([0,1,2]), xc='b3lyp5', temperature=300)
        mf.components['e'].grids.level = 5
        mf.conv_tol = 1e-12
        self._check_grad_fd(mf)

    def test_hess_zero_temperature(self):
        m = neo.M(atom='H 0 0 0; F 0 0 0.945', basis='ccpvdz', quantum_nuc=[0],
                  verbose=0)
        h_cneo = neo.CDFT(m, xc='b3lyp5').run().Hessian().kernel()
        hess = neo.ThermalCDFT(m, xc='b3lyp5', temperature=0).run().Hessian()
        h = hess.kernel()
        self.assertAlmostEqual(abs(h - h_cneo).max(), 0, 10)
        freq = hess.harmonic_analysis(m, h)['freq_wavenumber']
        self.assertAlmostEqual(freq[-1], 3869.636, 1)

    def _check_hess_fd(self, T, d=1e-4):
        def make(coords):
            m = neo.M(atom='; '.join(f'{s} {x} {y} {z}' for (s, _), (x, y, z)
                                     in zip(HCN, coords)),
                      basis='ccpvdz', quantum_nuc=[0], verbose=0)
            mf = neo.ThermalCDFT(m, xc='hf', temperature=T)
            mf.conv_tol = 1e-13
            mf.conv_tol_grad = 1e-9
            return mf
        c0 = numpy.array([[0., 0., z] for _, z in HCN])
        h = make(c0).run().Hessian().kernel()
        h = h.transpose(0,2,1,3).reshape(9,9)
        for k in (0, 2, 5, 8):
            g = []
            for sign in (1, -1):
                c = c0.copy()
                c[k//3, k%3] += sign * d
                g.append(make(c).run().Gradients().kernel().ravel())
            fd = (g[0] - g[1]) / (2 * d / lib.param.BOHR)
            self.assertAlmostEqual(abs(h[:,k] - fd).max(), 0, 5)

    def test_hess_fd(self):
        self._check_hess_fd(300)

    def test_hess_fd_high_temperature(self):
        self._check_hess_fd(4000)

if __name__ == "__main__":
    print("Full Tests for thermal CNEO")
    unittest.main()
