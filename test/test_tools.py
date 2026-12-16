#tests of the mesh tools and surface fields on shapes with known answers.
#run from this folder: python test_tools.py   (or pytest test_tools.py)
import numpy as np
import polygrav as pg


def icosphere(n_sub=3):
    t = (1 + 5**0.5) / 2
    V = [np.array(v, float) for v in [[-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],
                                      [0,-1,-t],[0,1,-t],[t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1]]]
    V = [v / np.linalg.norm(v) for v in V]
    F = [[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
         [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]]
    for _ in range(n_sub):
        mid, F2 = {}, []
        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                p = V[a] + V[b]; V.append(p / np.linalg.norm(p)); mid[k] = len(V) - 1
            return mid[k]
        for a, b, c in F:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            F2 += [[a,ab,ca],[b,bc,ab],[c,ca,bc],[ab,bc,ca]]
        F = F2
    return np.array(V), np.array(F, dtype=np.int32)


def cube(offset=(0.0, 0.0, 0.0)):
    V = np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)]) + offset
    F = np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],
                  [2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]], dtype=np.int32)
    return V, F


def test_read_obj_matches_obj2array():
    v0, f0 = pg.obj2array('a66391_1999kw4_secondary.obj')
    v1, f1 = pg.read_obj('a66391_1999kw4_secondary.obj')
    assert np.array_equal(v0, v1) and np.array_equal(f0, f1)


def test_check_mesh():
    c = pg.check_mesh(*icosphere(2))
    assert c['closed'] and c['consistent'] and c['outward'] and c['euler'] == 2
    V, F = cube()
    c = pg.check_mesh(V, F[:, ::-1])                      #all faces flipped: inward
    assert c['closed'] and c['consistent'] and not c['outward']
    F2 = F.copy(); F2[0] = F2[0, ::-1]                    #one face flipped
    assert not pg.check_mesh(V, F2)['consistent']
    assert not pg.check_mesh(V, F[1:])['closed']          #a face missing


def test_mass_properties_cube_away_from_origin():
    #the origin lies outside the body: signed tetrahedra are needed
    V, F = cube((10.0, -3.0, 2.0))
    vol, com, I = pg.mass_properties(V, F)
    assert np.isclose(vol, 1.0) and np.allclose(com, [10, -3, 2])
    assert np.allclose(I, np.eye(3) / 6.0)
    off, rot = pg.compute_principal_axes(V, F)
    assert np.allclose(off, [10, -3, 2])


def test_ellipsoid_moments_and_j2():
    a, b, c = 1.0, 0.9, 0.7
    V, F = icosphere(4)
    V = V * [a, b, c]
    vol, com, I = pg.mass_properties(V, F)
    assert np.isclose(vol, 4/3*np.pi*a*b*c, rtol=0.01) and np.allclose(com, 0, atol=1e-12)
    assert np.allclose(np.diag(I), vol/5 * np.array([b*b+c*c, a*a+c*c, a*a+b*b]), rtol=0.01)
    assert np.isclose(pg.j2_coefficient(V, F, 1.0), (a*a + b*b - 2*c*c) / 10, rtol=0.01)


def test_calc_polygrav_many_serial_and_parallel():
    V, F = icosphere(2)
    pts = np.random.default_rng(0).normal(size=(600, 3)) * 3
    a1, u1 = pg.calc_polygrav_many(pts, V, F)
    a2, u2 = pg.calc_polygrav_many(pts, V, F, nproc=2, chunk=100)
    assert np.array_equal(a1, a2) and np.array_equal(u1, u2)
    a0, u0 = pg.calc_polygrav(pts[5], V, F, pg.get_edges(F), pg.get_faces_on_edge(F, pg.get_edges(F)))
    assert np.allclose(a1[5], a0) and np.isclose(u1[5], u0)


def test_surface_field_sphere():
    V, F = icosphere(3)
    vol = pg.mass_properties(V, F)[0]
    GM = 1.0
    s = pg.surface_field(V, F, GM / vol, omega=0.0)
    r = np.linalg.norm(s['midpoints'], axis=1)
    assert np.all(s['slope_deg'] < 1.0)                                      #flat facets on a sphere
    assert np.allclose(s['a_normal'], -GM / r**2, rtol=0.01)
    assert np.allclose(s['U_grav'], GM / r, rtol=0.01)
    #spinning at the rate where the equator is weightless: a_normal ~ 0 there
    w = (GM / 1.0**3) ** 0.5
    s = pg.surface_field(V, F, GM / vol, omega=w)
    eq = np.abs(s['midpoints'][:, 2]) < 0.05
    assert np.all(np.abs(s['a_normal'][eq]) < 0.03 * GM)
    assert s['phi'][eq].mean() < s['phi'][~eq].mean()                         #the equator is the low


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('ok', name)
