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


def test_face_adjacency_and_components():
    V, F = icosphere(2)
    pairs = pg.face_adjacency(F)
    assert pairs.shape == (3 * len(F) // 2, 2) and np.all(pairs[:, 0] < pairs[:, 1])
    shared = [len(set(F[i]) & set(F[j])) for i, j in pairs]
    assert set(shared) == {2}                                              #neighbours share an edge
    assert np.all(np.bincount(pairs.ravel(), minlength=len(F)) == 3)       #three neighbours each
    z = pg.get_face_midpoints(V, F)[:, 2]
    lab = pg.face_components(pairs, len(F), np.abs(z) > 0.5)                #two polar caps
    assert set(lab) == {-1, 0, 1} and np.sum(lab == 0) == np.sum(lab == 1)
    assert np.all(z[lab == 0] * z[lab == 0][0] > 0) and np.all(z[lab == 1] * z[lab == 1][0] > 0)
    assert np.all(pg.face_components(pairs, len(F), np.zeros(len(F), bool)) == -1)
    assert np.all(pg.face_components(pairs, len(F)) == 0)
    cap = pg.face_components(pairs, len(F), z > 0.9)                        #sizes rank the labels
    big = pg.face_components(pairs, len(F), (z > 0.9) | ((z < -0.5)))
    assert np.sum(big == 0) > np.sum(big == 1)


def test_local_minima_and_basins():
    V, F = icosphere(4)
    pairs = pg.face_adjacency(F)
    c = pg.get_face_midpoints(V, F)
    field = c[:, 2] + 0.03 * np.sin(25 * c[:, 0])                           #global slope plus small bumps
    small = pg.local_minima(field, c, 0.15, pairs)
    large = pg.local_minima(field, c, 1.0, pairs)
    assert len(small) > 3 and len(large) == 1
    assert large[0] == small[0] == np.argmin(field)                        #lowest first
    assert np.all(np.diff(field[small]) >= 0)
    rim = pg.local_minima(field, c, 1.0, pairs, mask=c[:, 2] > 0.0)          #masked: the lowest allowed faces
    assert len(rim) >= 1 and np.all(c[rim, 2] > 0) and rim[0] == np.argmin(np.where(c[:, 2] > 0, field, np.inf))
    sub = pg.local_minima(field, c, 0.15, pairs, candidates=small[:2])      #candidates: a subset of those
    assert np.array_equal(sub, small[:2])
    basin = pg.grow_basins(c[:, 2], pairs, [np.argmin(c[:, 2])], 0.2)[0]
    expect = np.where(c[:, 2] <= c[:, 2].min() + 0.2)[0]
    assert np.array_equal(np.sort(basin), expect)
    two = pg.grow_basins(-np.abs(c[:, 2]), pairs, [np.argmax(c[:, 2]), np.argmin(c[:, 2])], 0.1)   #two polar basins
    assert len(two[0]) == len(two[1]) > 10 and not set(two[0]) & set(two[1])


def test_watershed_basins():
    V, F = icosphere(4)
    pairs = pg.face_adjacency(F)
    c = pg.get_face_midpoints(V, F)
    f = -np.abs(c[:, 2])                                                   #two polar minima, ridge at the equator
    n, s = np.argmax(c[:, 2]), np.argmin(c[:, 2])
    big = pg.watershed_basins(f, pairs, [n, s], 5.0)                       #delta larger than the whole range
    assert not set(big[0]) & set(big[1]) and len(big[0]) + len(big[1]) == len(F)
    assert np.mean(c[big[0], 2] >= -1e-9) > 0.97 and np.mean(c[big[1], 2] <= 1e-9) > 0.97   #split at the equator ridge
    small = pg.watershed_basins(f, pairs, [n, s], 0.1)
    assert np.array_equal(np.sort(small[0]), np.sort(pg.grow_basins(f, pairs, [n], 0.1)[0]))
    g = c[:, 2] + 0.03 * np.sin(25 * c[:, 0])                              #many small minima on a slope
    seeds = pg.local_minima(g, c, 0.15, pairs)
    ws = pg.watershed_basins(g, pairs, seeds, 0.3)
    assert len(seeds) > 3 and all(seeds[k] in ws[k] for k in range(len(seeds)))
    assert sum(len(b) for b in ws) == len(np.unique(np.concatenate(ws)))    #disjoint


def test_points_inside():
    V, F = icosphere(3)
    p = np.array([[0, 0, 0], [0.5, 0.2, 0.1], [0.9, 0, 0], [1.2, 0, 0], [0, -3, 0]], float)
    assert list(pg.points_inside(V, F, p)) == [True, True, True, False, False]
    V, F = cube((10.0, 0, 0))
    assert list(pg.points_inside(V, F, [[10.2, 0.2, -0.3], [0.0, 0, 0]])) == [True, False]


def test_equilibria_sphere_critical_ring():
    #a sphere (here: GM = 1, radius 1) spinning with omega^2 = GM / 1.5^3: the synchronous radius 1.5
    #is a ring of equilibria in the equatorial plane, at the potential -1.5 GM / 1.5
    V, F = icosphere(3)
    GM = 1.0
    G_rho = GM / pg.mass_properties(V, F)[0]
    w = (GM / 1.5**3) ** 0.5
    eq = pg.equilibrium_points(V, F, G_rho, w, r_max=2.5, spacing=0.25, z_levels=(-0.25, 0.0, 0.25))
    assert len(eq['points']) >= 4
    r = np.linalg.norm(eq['points'], axis=1)
    assert np.allclose(r, 1.5, rtol=0.02) and np.all(np.abs(eq['points'][:, 2]) < 0.02)
    assert np.allclose(eq['phi'], -1.5 * GM / 1.5, rtol=0.03)
    assert np.all(eq['height'] > 0.3)
    #nothing is at rest when spinning slowly: no equilibria within the search box
    assert len(pg.equilibrium_points(V, F, G_rho, 0.2 * w, r_max=2.5, spacing=0.25)['points']) == 0


def test_equilibria_ellipsoid_on_its_axes():
    a, b, c = 1.0, 0.8, 0.6
    V, F = icosphere(4)
    V = V * [a, b, c]
    GM = 1.0
    G_rho = GM / pg.mass_properties(V, F)[0]
    w = 0.5 ** 0.5
    eq = pg.equilibrium_points(V, F, G_rho, w, r_max=2.2, spacing=0.1, z_levels=(-0.1, 0.0, 0.1))
    p = eq['points']
    assert len(p) == 4
    on_x = np.abs(p[:, 1]) < 1e-6
    assert on_x.sum() == 2 and np.all(np.abs(p[:, 2]) < 1e-6)             #two on the long axis, two on the intermediate
    assert np.all(eq['residual'] < 1e-7)
    #the points are symmetric about the centre and match an independent 1-D root along the axis
    px = np.sort(p[on_x, 0]); py = np.sort(p[~on_x, 1])
    assert np.isclose(px[0], -px[1], atol=1e-6) and np.isclose(py[0], -py[1], atol=1e-6)
    edges = pg.get_edges(F); foe = pg.get_faces_on_edge(F, edges)
    def fx(x):
        return G_rho * pg.calc_polygrav(np.array([x, 0.0, 0.0]), V, F, edges, foe)[0][0] + w**2 * x
    lo, hi = 1.05, 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if fx(mid) * fx(lo) > 0 else (lo, mid)
    assert np.isclose(px[1], 0.5 * (lo + hi), atol=1e-5)
    assert np.all(eq['index'][on_x] == 1)                                   #saddles of the effective potential
    assert eq['phi'][0] <= eq['phi'][-1] and np.all(eq['height'] > 0)


def test_escape_margin_and_launch_speed():
    phi = np.array([-3.0, -2.0, -1.0, 0.0])
    eqs = np.array([-1.0, 5.0])
    assert np.allclose(pg.escape_margin(phi, eqs), [2.0, 1.0, 0.0, -1.0])
    assert np.allclose(pg.min_launch_speed(phi, eqs), [2.0, np.sqrt(2.0), 0.0, 0.0])


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('ok', name)
