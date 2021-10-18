This section details some of the main representations used in `aqml`.

## Many-body representation in a nutshell
MBR is perhaps the most popular type of representation, among the many variants in literature.

## BAML
[Todo]

## atomic Spectrum of Axilrod–Teller-Muto potential (aSLATM)
Several versions of SLATM are available. The most concise \& vectorized version is obtained through `numpy` \& `itertools`. Take as an example the generation of aSLATM for an atom with atomic index `ia0`.

The prerequisite is to generate all possible types of many-body terms, each being characterized by a tuple of Z's. I.e., the unique 1-body terms are:
```python
zsu1 = list(np.unique(zs)) 
```
Similarly, for 2- \& 3-body terms, the associated types are
```python
import itertools as ilt
zsu2 = list(itl.combinations_with_replacement(zsu1, 2))
zsu3 = list(itl.combinations_with_replacement(zsu1, 3))
```
E.g., for a molecule made up of `C` \& `H`, 
```python
zsu1 = [ (1,), (6,) ]
zsu2 = [(1, 1), (1, 6), (6, 6)]
zsu3 = [(1, 1, 1), (1, 1, 6), (1, 6, 6), (6, 6, 6)]
```

### 2-body terms
```python
x = np.linspace(r0, rcut, ngx); 
xJ  = (zs0[ia0]*zs0[jas]) * (const/wdr)*np.exp(-0.5*( x[:, None]-ds_ij[None, :])**2/wdr**2) # of size (ngx, nb)
```
then sum up the same atomic pair indicated by (Z_I, Z_J):
```
x1new = np.zeros((len(zsu1), ngx)) # ngx: number of grids along the x-axis
for jz, zj in enumerate(zsu1):
    x1new[jz] += np.einsum('xi->x', xJ[:, zj==zs[jas]])
```
Note that for the case of `zs[ia0]=6`, the 2-body term `(6,1)` is present, while the type `(1,6)` is not.

### 3-body terms

The Axilrod–Teller potential is a three-body potential that results from a third-order perturbation correction to the attractive 
London dispersion interactions (instantaneous induced dipole-induced dipole)

<img src="https://render.githubusercontent.com/render/math?math=e^{i \pi} = -1">
<dd><span class="mwe-math-element"><span class="mwe-math-mathml-inline mwe-math-mathml-a11y" style="display: none;"><math xmlns="http://www.w3.org/1998/Math/MathML" alttext="{\displaystyle V_{ijk}=E_{0}\left[{\frac {1+3\cos \gamma _{i}\cos \gamma _{j}\cos \gamma _{k}}{\left(r_{ij}r_{jk}r_{ik}\right)^{3}}}\right]}">
  <semantics>
    <mrow class="MJX-TeXAtom-ORD">
      <mstyle displaystyle="true" scriptlevel="0">
        <msub>
          <mi>V</mi>
          <mrow class="MJX-TeXAtom-ORD">
            <mi>i</mi>
            <mi>j</mi>
            <mi>k</mi>
          </mrow>
        </msub>
        <mo>=</mo>
        <msub>
          <mi>E</mi>
          <mrow class="MJX-TeXAtom-ORD">
            <mn>0</mn>
          </mrow>
        </msub>
        <mrow>
          <mo>[</mo>
          <mrow class="MJX-TeXAtom-ORD">
            <mfrac>
              <mrow>
                <mn>1</mn>
                <mo>+</mo>
                <mn>3</mn>
                <mi>cos</mi>
                <mo>⁡<!-- ⁡ --></mo>
                <msub>
                  <mi>γ<!-- γ --></mi>
                  <mrow class="MJX-TeXAtom-ORD">
                    <mi>i</mi>
                  </mrow>
                </msub>
                <mi>cos</mi>
                <mo>⁡<!-- ⁡ --></mo>
                <msub>
                  <mi>γ<!-- γ --></mi>
                  <mrow class="MJX-TeXAtom-ORD">
                    <mi>j</mi>
                  </mrow>
                </msub>
                <mi>cos</mi>
                <mo>⁡<!-- ⁡ --></mo>
                <msub>
                  <mi>γ<!-- γ --></mi>
                  <mrow class="MJX-TeXAtom-ORD">
                    <mi>k</mi>
                  </mrow>
                </msub>
              </mrow>
              <msup>
                <mrow>
                  <mo>(</mo>
                  <mrow>
                    <msub>
                      <mi>r</mi>
                      <mrow class="MJX-TeXAtom-ORD">
                        <mi>i</mi>
                        <mi>j</mi>
                      </mrow>
                    </msub>
                    <msub>
                      <mi>r</mi>
                      <mrow class="MJX-TeXAtom-ORD">
                        <mi>j</mi>
                        <mi>k</mi>
                      </mrow>
                    </msub>
                    <msub>
                      <mi>r</mi>
                      <mrow class="MJX-TeXAtom-ORD">
                        <mi>i</mi>
                        <mi>k</mi>
                      </mrow>
                    </msub>
                  </mrow>
                  <mo>)</mo>
                </mrow>
                <mrow class="MJX-TeXAtom-ORD">
                  <mn>3</mn>
                </mrow>
              </msup>
            </mfrac>
          </mrow>
          <mo>]</mo>
        </mrow>
      </mstyle>
    </mrow>
    <annotation encoding="application/x-tex">{\displaystyle V_{ijk}=E_{0}\left[{\frac {1+3\cos \gamma _{i}\cos \gamma _{j}\cos \gamma _{k}}{\left(r_{ij}r_{jk}r_{ik}\right)^{3}}}\right]}</annotation>
  </semantics>
</math></span><img src="https://wikimedia.org/api/rest_v1/media/math/render/svg/2cdc6b041a7597e2ac209a26987f2123daeea921" class="mwe-math-fallback-image-inline" aria-hidden="true" style="vertical-align: -3.171ex; width:36.723ex; height:7.509ex;" alt="
V_{ijk}= E_{0} \left[
\frac{1 + 3 \cos\gamma_{i} \cos\gamma_{j} \cos\gamma_{k}}{\left( r_{ij} r_{jk} r_{ik} \right)^3}
\right]
"></span></dd>

<img src="https://render.githubusercontent.com/render/math?math=
{\displaystyle V_{ijk}=E_{0}\left[{\frac {1+3\cos \gamma _{i}\cos \gamma _{j}\cos \gamma _{k}}{\left(r_{ij}r_{jk}r_{ik}\right)^{3}}}\right]}V_{ijk}= E_{0} \left[\frac{1 + 3 \cos\gamma_{i} \cos\gamma_{j} \cos\gamma_{k}}{\left( r_{ij}r_{jk} r_{ik}\right)^3}\right]">

where {\displaystyle r_{ij}}r_{ij} is the distance  between atoms {\displaystyle i}i and {\displaystyle j}j, and {\displaystyle \gamma _{i}}\gamma _{i} 
is the angle between the vectors {\displaystyle \mathbf {r} _{ij}}\mathbf{r}_{ij} and {\displaystyle \mathbf {r} _{ik}}\mathbf{r}_{ik}. 
The coefficient {\displaystyle E_{0}}E_{0} is positive and of the order {\displaystyle V\alpha ^{3}}V\alpha^{3}, where {\displaystyle V}V is 
the ionization energy and {\displaystyle \alpha }\alpha  is the mean atomic polarizability; the exact value of {\displaystyle E_{0}}E_{0} depends on the magnitudes of the dipole matrix elements and on the energies of the {\displaystyle p}p orbitals.


```python
xa = np.linspace(-wa/2.0, np.pi+wa/2., nga)
znew = np.zeros((nab,nab, ngx,ngx,nga))
const = 1./(np.sqrt(2*np.pi))
xJ  = (const/wdr) * np.exp(-0.5*( x[:, None]-ds_ij[None, :])**2/wdr**2) # of size (ngx, nb)
yK  = (const/wdr) * np.exp(-0.5*( x[:, None]-ds_ik[None, :])**2/wdr**2) # of size (ngx, nb)
aJK = (const/wda) * np.exp(-0.5*(xa[:, None]-a_ijk[None, :])**2/wda**2) # size: (nga, nb)
x3 = prefactor * (zs0[ia0]*zs0[jas]*zs0[kas]) * np.einsum('xj,yj,aj->xyaj', xJ, yK, aJK) 
```

At last, combine (sum up) the 3-body terms of the same type, as indicated by (Z_I, Z_J, Z_K),
```python
x3new = np.zeros((nzp, ngx,ngx,nga))
for zj,zk in zsp:
    ft_jk = np.logical_and(zs0[jas]==zj,zs0[kas]==zk)
    ft_kj = np.logical_and(zs0[jas]==zk,zs0[kas]==zj)
    lbs.append( (zj,zk) )
    ft = np.logical_or(ft_jk, ft_kj)
    x3new[ zsp.index((zj,zk)) ] = fun('xyaj->xya', x3[:,:,:, ft])
```
