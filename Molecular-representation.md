This section details some of the main representations used in `aqml`.

## Many-body representation in a nutshell
Among the several categories of representation in literature, MBR constitutes the largest part.

## BAML
[Todo]

## SLATM and aSLATM
Several versions of SLATM are available. The most concise \& vectorized version is obtained through `numpy` alone.

```python
class xslatm(object):
    
    def __init__(self, mobj, #zs, cs, ds=None, 
                 zs0=None,
                 xparam={},
                 use_pyscf_lib_einsum=F):
        self.use_pyscf_lib_einsum = use_pyscf_lib_einsum
        self.zs = mobj._zs #np.array(zs, dtype=np.int32)
        self.cs = mobj._coords #np.array(cs)
        #if ds is not None: ds = ssd.squareform(ssd.pdist(self.cs))
        self.ds = mobj.ds #ds 
        self.pls = mobj.pls 
        self.cns = mobj.cns 
        self.ias = np.arange(len(self.zs))
        self.cos3 = cosijk(self.cs, self.ds)
        self.ang3 = np.arccos(self.cos3)
        if zs0 is None: zs0 = self.zs.copy()
        self.zsu1 = list(np.unique(zs0)) 
        self.zsu2 = list(itl.combinations_with_replacement(self.zsu1, 2))
        self.zsu3 = list(itl.combinations_with_replacement(self.zsu1, 3))

        xparam0 = { 'rinv': F, 
                    'r0': 0.2, 
                    'rpower': 3, 
                    'rcut':6.0, 
                    'step':[0.05, 0.05], 
                    'sigma': [0.1, 0.1],
                    'wz':T, 'zeff':F }
        _xparam = xparam0.copy()
        _xparam.update( xparam )
        self.xparam = _xparam


    def xgrids1_a(self, ia0,
                  debug=F): 
        r"""
          compute 2-body terms of revised SLATM

        Args:
            `rs0`: interatomic distances in (Bohr)
        Returns:
            `x2`: 2-body features as a 1d array
        """
        zs0, rs0 = [ self.zs, self.ds ]
        xparam = self.xparam
        na = rs0.shape[0] #mrc.na; ds = mrc.ds_bohr
        iats = np.setdiff1d(np.arange(na), [ia0])
        rcut = xparam['rcut']
        jas = iats[ rs0[ia0,iats]<=rcut ]
        nab = jas.shape[0] # number of neighboring atoms
        ias = np.array([ia0]*nab, dtype=np.int32)
        ds_ij = ds_ji = rs0[(ias,jas)]
        rp = xparam['rpower']
        prefactor = 1./(ds_ij*ds_ji)**rp
        if xparam['wz']:
            if xparam['zeff']:
                raise Exception('Todo')
            prefactor *= (zs0[ia0]*zs0[jas])
        rstep = xparam['step'][0]
        r0 = xparam['r0'] # 0.2 #
        ngx = int(np.ceil((rcut-r0)/rstep)) 
        x = np.linspace(r0, rcut, ngx) 
        wdr = xparam['sigma'][0]
        const = 1./(np.sqrt(2*np.pi))
        xJ  = prefactor * (const/wdr)*np.exp(-0.5*( x[:, None]-ds_ij[None, :])**2/wdr**2) # of size (ngx, nb)
        zsa = self.zsu1
        nza = len(zsa)
        x1new = np.zeros((nza, ngx))
        lbs = []
        for jz, zj in enumerate(zsa):
            lbs.append( (zj,) )
            x1new[jz] += np.einsum('xi->x', xJ[:, zj==zs0[jas]])
        dx = rstep
        return {'%d_a2'%ia0:lbs}, x1new, dx



    def xgrids1_b(self, b,
                  debug=F): 
        r"""
          compute 2-body terms of revised SLATM

        Args:
            `rs0`: interatomic distances in (Bohr)
        Returns:
            `x2`: 2-body features as a 1d array
        """
        xparam = self.xparam
        zs0, rs0 = [ self.zs, self.ds ]
        ia0, ja0 = b
        dij = dji = rs0[ia0,ja0]
        rp = xparam['rpower']
        prefactor = 1./(dij*dji)**rp
        if xparam['wz']:
            if xparam['zeff']:
                raise Exception('Todo')
            prefactor *= (zs0[ia0]*zs0[ja0])
        rstep = xparam['step'][0]
        r0 = xparam['r0'] # 0.2 #
        rcut = xparam['rcut']
        ngx = int(np.ceil((rcut-r0)/rstep)) 
        x = np.linspace(r0, rcut, ngx) 
        wdr = xparam['sigma'][0]
        const = 1./(np.sqrt(2*np.pi))
        x1  = prefactor * (const/wdr)*np.exp(-0.5*( x - dij)**2/wdr**2)
        dx = rstep
        return {'b2':None}, x1, dx


    def xgrids3_a(self, ia0,
                 debug=F): 
        r"""
          compute 3-body terms of revised SLATM

        The Axilrod–Teller potential is a three-body potential that results from a third-order perturbation correction to the attractive 
        London dispersion interactions (instantaneous induced dipole-induced dipole)

            {\displaystyle V_{ijk}=E_{0}\left[{\frac {1+3\cos \gamma _{i}\cos \gamma _{j}\cos \gamma _{k}}{\left(r_{ij}r_{jk}r_{ik}\right)^{3}}}\right]}
            V_{ijk}= E_{0} \left[
            \frac{1 + 3 \cos\gamma_{i} \cos\gamma_{j} \cos\gamma_{k}}{\left( r_{ij} r_{jk} r_{ik} \right)^3}
            \right]
        where {\displaystyle r_{ij}}r_{ij} is the distance  between atoms {\displaystyle i}i and {\displaystyle j}j, and {\displaystyle \gamma _{i}}\gamma _{i} 
        is the angle between the vectors {\displaystyle \mathbf {r} _{ij}}\mathbf{r}_{ij} and {\displaystyle \mathbf {r} _{ik}}\mathbf{r}_{ik}. 
        The coefficient {\displaystyle E_{0}}E_{0} is positive and of the order {\displaystyle V\alpha ^{3}}V\alpha^{3}, where {\displaystyle V}V is 
        the ionization energy and {\displaystyle \alpha }\alpha  is the mean atomic polarizability; the exact value of {\displaystyle E_{0}}E_{0} depends on 
        the magnitudes of the dipole matrix elements and on the energies of the {\displaystyle p}p orbitals.

        Args:
            `rs0`: interatomic distances in (Bohr)
        Returns:
            `x3`: 3-body features as a 3d array
        """
        xparam = self.xparam
        zs0, rs0, cos3, ang3 = [self.zs, self.ds, self.cos3, self.ang3]    
        na = rs0.shape[0] #mrc.na; ds = mrc.ds_bohr
        iats = np.arange(na)
        rcut = xparam['rcut']
        atsr = iats[ np.logical_and(rs0[ia0]<=rcut, iats!=ia0) ]
        nab = atsr.shape[0]
        atsp = np.array(list(itl.combinations(atsr, 2)), dtype=np.int32)
        if debug:
            print('  atsp = ', atsp)
            print('  zs_atsp = ', zs0[atsp])
        ia = ia0; jas = atsp[:,0]; kas = atsp[:,1]
        nb = len(jas)
        ias  =  np.array([ia0]*nb, dtype=np.int32)
        a_ijk = ang3[(ias, jas, kas)]
        ca_ijk = cos3[(ias, jas, kas)]
        ca_jik = cos3[(jas, ias, kas)]
        ca_kij = cos3[(kas, ias, jas)]
        ds_ij = rs0[(ias, jas)]
        ds_ik = rs0[(ias, kas)]
        ds_jk = rs0[(jas, kas)]
        scale = 1.0 # in the original Axilrod–Teller potential, scale=3.0
        rp = xparam['rpower']
        prefactor = (1. + scale*ca_ijk*ca_jik*ca_kij)/(ds_ij*ds_jk*ds_ik)**rp
        if xparam['wz']:
            if xparam['zeff']:
                raise Exception('Todo')
            prefactor *= (zs0[ia0]*zs0[jas]*zs0[kas])
        #if invr: dsp = 1.0/dsp
        rstep, astep = xparam['step']
        wdr, wda = xparam['sigma']
        r0 = xparam['r0'] # 0.2 #
        ngx = int(np.ceil((rcut-r0)/rstep)); 
        wa = 5.0*wda
        nga = int(np.ceil((np.pi+wa)/astep))
        self.ngx = ngx 
        self.nga = nga 
        x = np.linspace(r0, rcut, ngx); xa = np.linspace(-wa/2.0, np.pi+wa/2., nga)
        znew = np.zeros((nab,nab, ngx,ngx,nga))
        const = 1./(np.sqrt(2*np.pi))
        xJ  = (const/wdr) * np.exp(-0.5*( x[:, None]-ds_ij[None, :])**2/wdr**2) # of size (ngx, nb)
        yK  = (const/wdr) * np.exp(-0.5*( x[:, None]-ds_ik[None, :])**2/wdr**2) # of size (ngx, nb)
        aJK = (const/wda) * np.exp(-0.5*(xa[:, None]-a_ijk[None, :])**2/wda**2) # size: (nga, nb)
        zsp = self.zsu2
        fun = lib.einsum if self.use_pyscf_lib_einsum else np.einsum
        x3 = prefactor * fun('xj,yj,aj->xyaj', xJ, yK, aJK) ##################
        nzp = len(zsp)
        x3new = np.zeros((nzp, ngx,ngx,nga))
        lbs = []
        for zj,zk in zsp:
            ft_jk = np.logical_and(zs0[jas]==zj,zs0[kas]==zk)
            ft_kj = np.logical_and(zs0[jas]==zk,zs0[kas]==zj)
            lbs.append( (zj,zk) )
            ft = np.logical_or(ft_jk, ft_kj)
            if debug:
                print('  zjk=', (zj,zk), '#matches=', np.sum(ft))
            x3new[ zsp.index((zj,zk)) ] = fun('xyaj->xya', x3[:,:,:, ft])
        dvol = rstep**2 * astep ## for L2 dist & Gaussian kernel
        return {'%d_a3'%ia0:lbs}, x3new, dvol
```
