import numpy as np
import os
import ctypes

# the compiled library: beside this file, or wherever $POLYGRAV_LIB points (e.g. a build kept
# outside the repo)
_LIB = os.environ.get('POLYGRAV_LIB') or os.path.join(os.path.dirname(os.path.realpath(__file__)),'libpolygrav.so')
libpolygrav = ctypes.CDLL(_LIB)

# Define function argument and return types
libpolygrav.polyGrav.restype = None
libpolygrav.polyGrav.argtypes = [
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS'), # r_field
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags='C_CONTIGUOUS'), # verts
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags='C_CONTIGUOUS'), # faces
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags='C_CONTIGUOUS'), # edges
    np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags='C_CONTIGUOUS'), # faces_on_edge
    ctypes.c_int, # num_faces
    ctypes.c_int, # num_edges
    np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS'), # dU 
    np.ctypeslib.ndpointer(dtype=np.float64,ndim=1, flags='C_CONTIGUOUS') #U
]

def calc_polygrav(r_field, verts, faces, edges, faces_on_edge):
    # add some error checking here.
    dU = np.zeros(3, dtype=np.float64)
    U=np.zeros(1,dtype=np.float64)
    libpolygrav.polyGrav(r_field.astype(np.float64), 
                        verts.astype(np.float64), 
                        faces.astype(np.int32), 
                        edges.astype(np.int32), 
                        faces_on_edge.astype(np.int32), 
                        len(faces), 
                        len(edges),
                        dU, U)
    return dU, U[0]



#some utilities:
def obj2array(obj_file): 
    obj = np.genfromtxt(obj_file, dtype=[('vf', 'S1'), ('x', 'f8'), ('y', 'f8'), ('z', 'f8')])
    facesInd = np.where(obj['vf'] == b'f')[0]
    vertsInd = np.where(obj['vf'] == b'v')[0]


    verts = np.column_stack([
                            obj['x'][vertsInd], 
                            obj['y'][vertsInd], 
                            obj['z'][vertsInd]]).astype(np.float64)

    faces = np.column_stack([
                            obj['x'][facesInd], 
                            obj['y'][facesInd], 
                            obj['z'][facesInd]]).astype(np.int32)
    faces -= 1 #python = zero indexing

    return verts, faces

def obj2array_porter(obj_file):
    #deal with Simon Porter's odd arrokoth .obj file


    obj = np.genfromtxt(obj_file, dtype=[('vf', 'S2'), ('x', 'f8'), ('y', 'f8'), ('z', 'f8')])
    # facesInd = np.where(obj['vf'] == b'f')[0]
    vertsInd = np.where(obj['vf'] == b'v')[0]
    normalsInd = np.where(obj['vf'] == b'vn')[0]

    verts = np.column_stack([
                            obj['x'][vertsInd], 
                            obj['y'][vertsInd], 
                            obj['z'][vertsInd]]).astype(np.float64)

    normals = np.column_stack([
                            obj['x'][normalsInd], 
                            obj['y'][normalsInd], 
                            obj['z'][normalsInd]]).astype(np.float64)

    with open(obj_file, "r") as file:
        lines = [line.strip() for line in file if line.startswith('f')]
    
    faces = np.zeros((len(lines),3)).astype(np.int32)
    for i, line in enumerate(lines):
        faces[i] = [int(x.split("/")[0]) for x in line.split()[1:]]

    faces -= 1 #python = zero indexing

    # quit()

    return verts, faces, normals


def obj2array_spencer(obj_file):
    #deal with Spencer 2020 .obj arrokoth file


    obj = np.genfromtxt(obj_file, dtype=[('vf', 'S2'), ('x', 'f8'), ('y', 'f8'), ('z', 'f8')])
    # facesInd = np.where(obj['vf'] == b'f')[0]
    vertsInd = np.where(obj['vf'] == b'v')[0]
    normalsInd = np.where(obj['vf'] == b'vn')[0]

    verts = np.column_stack([
                            obj['x'][vertsInd], 
                            obj['y'][vertsInd], 
                            obj['z'][vertsInd]]).astype(np.float64)

    normals = np.column_stack([
                            obj['x'][normalsInd], 
                            obj['y'][normalsInd], 
                            obj['z'][normalsInd]]).astype(np.float64)

    with open(obj_file, "r") as file:
        lines = [line.strip() for line in file if line.startswith('f')]
    
    faces = np.zeros((len(lines),3)).astype(np.int32)
    for i, line in enumerate(lines):
        faces[i] = [int(x.split("//")[0]) for x in line.split()[1:]]

    faces -= 1 #python = zero indexing

    # quit()

    return verts, faces, normals

def get_face_midpoints(verts,faces):
    return np.mean(verts[faces], axis=1)


def reorder_faces(verts, faces):
    #change ordering of faces so all surface normals will point outwards

    #get direction to center of each face:
    face_directions = get_face_midpoints(verts,faces)
    face_directions /= np.linalg.norm(face_directions, axis=1)[:,np.newaxis]

    # Compute edge vectors for each face
    edge1 = verts[faces[:,1]] - verts[faces[:,0]]
    edge2 = verts[faces[:,2]] - verts[faces[:,0]]

    # Compute face normals
    face_normals = np.cross(edge1, edge2)
    face_normals /= np.linalg.norm(face_normals, axis=1)[:, np.newaxis]

    # Ensure normal points outward
    dot_products = np.sum(face_directions*face_normals, axis=1)

    # Check and adjust normals if needed
    dot_products = np.sum(face_directions * face_normals, axis=1)
    faces_to_flip = np.where(dot_products < 0)[0]
    faces[faces_to_flip, [1, 2]] = faces[faces_to_flip, [2, 1]]
    return faces

def get_face_normals(verts, faces):
    #get direction to center of each face:
    face_directions = get_face_midpoints(verts,faces)
    face_directions /= np.linalg.norm(face_directions, axis=1)[:,np.newaxis]

    # Compute edge vectors for each face
    edge1 = verts[faces[:,1]] - verts[faces[:,0]]
    edge2 = verts[faces[:,2]] - verts[faces[:,0]]

    # Compute face normals
    face_normals = np.cross(edge1, edge2)
    face_normals /= np.linalg.norm(face_normals, axis=1)[:, np.newaxis]

    # Ensure normal points outward
    dot_products = np.sum(face_directions*face_normals, axis=1)
    # assert(np.all(dot_products>=0.0)) #assert all normals pointed outwards

    return face_normals


def get_face_normals_porter(verts, faces, vertex_normals):
    #get direction to center of each face:
    face_directions = get_face_midpoints(verts,faces)
    face_directions /= np.linalg.norm(face_directions, axis=1)[:,np.newaxis]

    # Compute edge vectors for each face
    edge1 = verts[faces[:,1]] - verts[faces[:,0]]
    edge2 = verts[faces[:,2]] - verts[faces[:,0]]

    # Compute face normals
    face_normals = np.cross(edge1, edge2)
    face_normals /= np.linalg.norm(face_normals, axis=1)[:, np.newaxis]

    reference_normals = vertex_normals[faces[:,0]] #grab the vertex normal from the first of the three vertices
    # print(reference_normals)
    # print(np.shape(verts), np.shape(faces), np.shape(vertex_normals))
    # print(np.shape(faces), np.shape(faces[:,0]))
    # print(np.shape(reference_normals))

    dot_products = np.sum(face_normals*reference_normals, axis=1)
    normals_to_flip = np.where(dot_products < 0.0)[0]
    print(len(normals_to_flip))
    face_normals[normals_to_flip] *= -1

    # Ensure normal points outward
    dot_products = np.sum(reference_normals*face_normals, axis=1)
    assert(np.all(dot_products>=0.0)) #assert all normals pointed outwards

    return face_normals


def get_edges(faces):
    #get all the edges
    edges_all = np.vstack([faces[:,0:2], faces[:,1:], faces[:,[2,0]]])
    edges_ordered =np.sort(edges_all, axis=1)
    edges = np.unique(edges_ordered, axis=0)
    return edges

def get_faces_on_edge(faces, edges):
    #get the two faces on each edge (in ascending order), for edges as given by get_edges.
    #sorts the faces' edges instead of searching every face for every edge, so it stays fast
    #for meshes with millions of faces
    faces = np.asarray(faces)
    edges = np.asarray(edges)
    n_faces = len(faces)
    face_edges = np.sort(np.vstack([faces[:,0:2], faces[:,1:], faces[:,[2,0]]]), axis=1).astype(np.int64)
    owner = np.tile(np.arange(n_faces), 3)
    nv = int(max(face_edges.max(), edges.max())) + 1
    code = face_edges[:,0]*nv + face_edges[:,1]
    order = np.argsort(code, kind='stable')
    code = code[order]
    owner = owner[order]

    edge_code = np.sort(edges, axis=1).astype(np.int64)
    edge_code = edge_code[:,0]*nv + edge_code[:,1]
    first = np.searchsorted(code, edge_code, side='left')
    last = np.searchsorted(code, edge_code, side='right')
    n_on_edge = last - first
    if np.any(n_on_edge != 2):
        #every edge of a closed polyhedron belongs to exactly two faces
        raise ValueError("%d edges do not belong to exactly two faces: is the mesh closed?"
                         % np.sum(n_on_edge != 2))

    faces_on_edge = np.sort(np.column_stack([owner[first], owner[first+1]]), axis=1)
    return faces_on_edge

def _principal_rotation(inertia):
    #eigenvectors of the inertia tensor, smallest moment first (columns)
    eigVal, eigVec = np.linalg.eig(inertia)
    order = np.argsort(eigVal)
    return eigVec[:,order]

def recenter_shape(verts,faces, align_principal_axes=True):
    #oftentimes .obj files are provided in a non-principal axis aligned and centered format
    #this may not be what we want for dynamics simulations
    #but use this function at your own risk!
    #(verts is shifted in place to the centre of mass, as before)
    V, R, I = mass_properties(verts, faces)
    verts -= R #center on center of mass
    if align_principal_axes:
        verts = np.dot(verts, _principal_rotation(I)) #rotate verts to principal axis alignment
    return verts

def recenter_shape_porter(verts,faces, vertex_normals, align_principal_axes=True):
    #oftentimes .obj files are provided in a non-principal axis aligned and centered format
    #this may not be what we want for dynamics simulations
    #but use this function at your own risk!
    V, R, I = mass_properties(verts, faces)
    verts -= R #center on center of mass
    if align_principal_axes:
        eigVec = _principal_rotation(I)
        verts = np.dot(verts, eigVec)
        vertex_normals = np.dot(vertex_normals, eigVec)
    return verts, vertex_normals


def compute_principal_axes(verts, faces):
    #compute the offset and rotation matrix that would rotate a shape model to principal axis alignment
    V, offset, I = mass_properties(verts, faces)
    return offset, _principal_rotation(I)





def polygrav_slow(r_field, sigma, verts, faces, edges, faces_on_edge, G=6.67430e-11):
    #dont use this....
    # This function calculates the gravitational acceleration and potential around a
    # polyhedron shape model at an exterior point. The polyhedron is defined by
    # triangular facets. This algorithm is defined in Werner & Scheeres, 1996
    #
    # This function is adapted from the matlab version written by Alex Meyer
    #
    # INPUTS:
    #   r_field: field point exterior to the polyhedron at which to calculate
    #            the gravitational acceleration
    #   sigma: mass density of the polyhedron [mks units]
    #   verts: numpy array where row i corresponds to the coordinates of vertex i
    #   facet: numpy array where row i gives the three vertices that define a
    #          face of the polyhedron
    #   edge: numpy array where row i gives the two vertices that define
    #         an edge of a face
    #   faces_on_edge: numpy array where row i gives the two faces that form edge i
    #
    # OUTPUT:
    #   dU: 3x1 gravitational acceleration at point R_field

    # G = 6.67430e-11

    dU_face = np.zeros(3)
    U_face = 0.0
    nhat_faces = np.empty((len(faces[:,0]),3))
    #iterate over faces
    for i in range(0,len(faces[:,0])): #loop through faces
        #the three vertices making up the face:
        r1 = verts[faces[i,0]]
        r2 = verts[faces[i,1]]
        r3 = verts[faces[i,2]]
        
        #two vectors along the edges to define surface normal:
        e1, e2 = r2-r1, r3-r1
        nhat = np.cross(e1,e2) #surface normal
        nhat /= np.linalg.norm(nhat) #make unit vector

        #ensure surface normal points outwards
        if np.dot(nhat, r1) < 0.0: 
            nhat = -nhat

        nhat_faces[i,:] = nhat #store surface normal

        #compute wf coefficient:
        #coordinates of 3 vertices relative to field point
        a,b,c = r1-r_field, r2-r_field, r3-r_field
        a_mag, b_mag, c_mag = np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(c)
        wf = 2*np.arctan2(np.dot(a, np.cross(b,c)), \
            a_mag*b_mag*c_mag + a_mag*np.dot(b,c) + b_mag*np.dot(c,a) + c_mag*np.dot(a,b))

        #Ff dyad
        Ff = np.outer(nhat, nhat)

        #vector from field point to face
        rf = r1 - r_field

        #add acceleration
        dU_face += np.dot(Ff, rf)*wf
        U_face += np.dot(rf, np.dot(Ff, rf))*wf

    #iterate over edges:
    dU_edge = np.zeros(3)
    U_edge = 0.0
    for i in range(0, len(edges[:,0])):
        #get coordinates of the vertices of the edge
        r1 = verts[edges[i,0]]
        r2 = verts[edges[i,1]]


        #get edge length
        e_vec = r1-r2
        e = np.linalg.norm(e_vec)
        #get vector from field point to each vertex:
        a_vec = r1-r_field
        a = np.linalg.norm(a_vec)
        b_vec = r2-r_field
        b = np.linalg.norm(b_vec)

        #get Le coefficient:
        Le = np.log((a+b+e)/(a+b-e))

        #get Ee dyad
        nhat_a = nhat_faces[faces_on_edge[i,0]] #surface normals of faces a and b
        nhat_b = nhat_faces[faces_on_edge[i,1]]
        
        nhat_a_e = np.cross(e_vec, nhat_a) #normal to edge in face a plane
        nhat_a_e /= np.linalg.norm(nhat_a_e)

        nhat_b_e = np.cross(e_vec, nhat_b)
        nhat_b_e /= np.linalg.norm(nhat_b_e)
        #get vector normal to edge in face a to check vector direction
        other_vert_a = verts[faces[faces_on_edge[i,0],0]]
        #want to make sure we are selecting the 3rd vertex (not the two on the edge)
        if np.all(other_vert_a == r1) or np.all(other_vert_a == r2):
            other_vert_a = verts[faces[faces_on_edge[i,0],1]]
            if np.all(other_vert_a == r1) or np.all(other_vert_a == r2):
                other_vert_a = verts[faces[faces_on_edge[i,0],2]]
                if np.all(other_vert_a == r1) or np.all(other_vert_a == r2):
                    print('something is wrong')
                    quit()
        other_vert_b = verts[faces[faces_on_edge[i,1],0]]
        #want to make sure we are selecting the 3rd vertex (not the two on the edge)
        if np.all(other_vert_b == r1) or np.all(other_vert_b == r2):
            other_vert_b = verts[faces[faces_on_edge[i,1],1]]
            if np.all(other_vert_b == r1) or np.all(other_vert_b == r2):
                other_vert_b = verts[faces[faces_on_edge[i,1],2]]
                if np.all(other_vert_b == r1) or np.all(other_vert_b == r2):
                    print('something is wrong')
                    quit()
        e_vec_a = other_vert_a - r1 #vector poingint in face a
        e_vec_b = other_vert_b - r1 #vector pointing in face b

        if np.dot(nhat_a_e,e_vec_a) > 0.0:
            nhat_a_e = -nhat_a_e
        if np.dot(nhat_b_e, e_vec_b) > 0.0:
            nhat_b_e = -nhat_b_e

        Ee = np.outer(nhat_a, nhat_a_e) + np.outer(nhat_b, nhat_b_e)

        #re vector
        re = r1 - r_field

        #add acceleration:
        dU_edge += np.dot(Ee, re)*Le
        U_edge += np.dot(re, np.dot(Ee, re))*Le

    dU = -G*sigma*dU_edge + G*sigma*dU_face
    U = 0.5*G*sigma*U_edge - 0.5*G*sigma*U_face
    return dU, U



# ---------------------------------------------------------------------------------------------
# Mesh tools and surface fields, vectorised (fast for meshes of millions of facets)
# ---------------------------------------------------------------------------------------------

def read_obj(obj_file):
    #fast reader for large .obj files: vertices (nv,3) float64 and faces (nf,3) int32, 0-based.
    #reads only 'v x y z' and 'f a b c' lines ('f a/t/n ...' also works)
    vlines, flines = [], []
    with open(obj_file, 'rb') as fh:
        for line in fh:
            if line.startswith(b'v '):
                vlines.append(line[2:])
            elif line.startswith(b'f '):
                flines.append(line[2:])
    verts = np.array(b' '.join(vlines).split(), dtype=np.float64).reshape(-1, 3)
    tokens = b' '.join(flines).split()
    if tokens and b'/' in tokens[0]:
        tokens = [t.split(b'/')[0] for t in tokens]
    faces = (np.array(tokens, dtype=np.int64).reshape(-1, 3) - 1).astype(np.int32)
    return verts, faces

def face_normals_and_areas(verts, faces):
    #unit normals from the vertex order (outward when faces are counter-clockwise seen from
    #outside, which check_mesh tests) and areas. Unlike get_face_normals, this does not look at
    #the direction from the origin, so it is right for concave shapes
    a, b, c = (verts[faces[:,k]] for k in range(3))
    n = np.cross(b - a, c - a)
    norm = np.linalg.norm(n, axis=1)
    return n / norm[:,np.newaxis], 0.5 * norm

def check_mesh(verts, faces):
    #is the mesh closed (every edge on exactly two faces), consistently ordered (every edge run
    #once in each direction) and outward-facing (positive volume)? Returns a dict
    faces = np.asarray(faces)
    half = np.vstack([faces[:,0:2], faces[:,1:], faces[:,[2,0]]]).astype(np.int64)
    nv = int(half.max()) + 1
    code = np.sort(half, axis=1)
    code = code[:,0]*nv + code[:,1]
    _, counts = np.unique(code, return_counts=True)
    directed = half[:,0]*nv + half[:,1]
    consistent = (len(np.unique(directed)) == len(directed)
                  and bool(np.all(np.isin(half[:,1]*nv + half[:,0], directed))))
    volume = mass_properties(verts, faces)[0]
    return {'n_vertices': len(verts), 'n_faces': len(faces), 'n_edges': len(counts),
            'euler': len(verts) - len(counts) + len(faces),
            'closed': bool(np.all(counts == 2)), 'consistent': bool(consistent),
            'outward': bool(volume > 0), 'volume': float(volume)}

def mass_properties(verts, faces):
    #volume, centre of mass and inertia tensor about the centre of mass, for unit density.
    #Sums signed tetrahedra (origin, a, b, c), so it is right for concave shapes too
    #(Tonon 2004). Multiply the inertia tensor by the density for physical units
    a, b, c = (verts[faces[:,k]] for k in range(3))
    A = np.stack([a, b, c], axis=2) #columns a, b, c
    det = np.linalg.det(A) #6 x signed tetrahedron volume
    volume = det.sum() / 6.0
    com = (det[:,np.newaxis] * (a + b + c)).sum(axis=0) / (4.0 * det.sum())
    canon = (np.ones((3,3)) + np.eye(3)) / 120.0
    C = np.einsum('n,nij,jk,nlk->il', det, A, canon, A) #second moments about the origin
    C -= volume * np.outer(com, com) #... about the centre of mass
    inertia = np.trace(C) * np.eye(3) - C
    return float(volume), com, inertia

def j2_coefficient(verts, faces, r_ref):
    #unnormalised J2 of the uniform-density shape about its centre of mass, along the mesh's
    #own z axis: (I_zz - (I_xx + I_yy)/2) / (M r_ref^2). r_ref in the units of verts
    volume, com, I = mass_properties(verts, faces)
    return float((I[2,2] - 0.5*(I[0,0] + I[1,1])) / (volume * r_ref**2))

_POOL = {}

def _pool_init(verts, faces, edges, faces_on_edge):
    _POOL.update(verts=verts, faces=faces, edges=edges, faces_on_edge=faces_on_edge)

def _pool_chunk(points):
    return calc_polygrav_many(points, _POOL['verts'], _POOL['faces'], _POOL['edges'], _POOL['faces_on_edge'])

def calc_polygrav_many(points, verts, faces, edges=None, faces_on_edge=None, nproc=1, chunk=256):
    #calc_polygrav at many points (n,3): returns acceleration (n,3) and potential (n,), with
    #G = density = 1 as calc_polygrav. nproc > 1 spreads the points over processes (fork).
    #For meshes over ~350k faces, older builds of libpolygrav need a larger stack (ulimit -s)
    if edges is None or faces_on_edge is None:
        edges = get_edges(faces)
        faces_on_edge = get_faces_on_edge(faces, edges)
    verts = np.ascontiguousarray(verts, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    edges = np.ascontiguousarray(edges, dtype=np.int32)
    faces_on_edge = np.ascontiguousarray(faces_on_edge, dtype=np.int32)
    points = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if nproc > 1 and len(points) > chunk:
        import multiprocessing as mp
        parts = [points[i:i+chunk] for i in range(0, len(points), chunk)]
        with mp.get_context('fork').Pool(nproc, _pool_init, (verts, faces, edges, faces_on_edge)) as pool:
            out = pool.map(_pool_chunk, parts)
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
    accel = np.empty((len(points), 3))
    potential = np.empty(len(points))
    for i, r in enumerate(points):
        accel[i], potential[i] = calc_polygrav(np.ascontiguousarray(r), verts, faces, edges, faces_on_edge)
    return accel, potential

def surface_field(verts, faces, G_rho, omega, spin_axis=(0.0, 0.0, 1.0), nproc=1, gravity=None):
    #gravity and spin at the centre of every face, for a uniform-density body spinning at a
    #constant rate omega [rad/s] about spin_axis (through the origin of verts). As
    #example/surface_slopes.py, extended. G_rho = G * density in units matching verts
    #(e.g. GM / volume). gravity = (accel (nf,3), potential (nf,)) per unit G_rho, if already
    #computed. Returns a dict of per-face arrays:
    #  midpoints, normals, areas
    #  a_grav, U_grav      gravitational acceleration and potential (positive, GM/r far away)
    #  a_net               a_grav plus the centrifugal acceleration
    #  phi                 effective potential -U_grav - |omega x r|^2 / 2 (lower = downhill)
    #  slope_deg           angle between a_net and the inward normal
    #  a_normal            a_net . outward normal: < 0 holds material down, > 0 lofts it
    #  height              (phi - <phi>) / <|a_net|>, area-weighted means: geopotential height
    midpoints = get_face_midpoints(verts, faces)
    normals, areas = face_normals_and_areas(verts, faces)
    if gravity is None:
        gravity = calc_polygrav_many(midpoints, verts, faces, nproc=nproc)
    a_grav = gravity[0] * G_rho
    U_grav = gravity[1] * G_rho
    w = omega * np.asarray(spin_axis, dtype=np.float64) / np.linalg.norm(spin_axis)
    w_x_r = np.cross(w, midpoints)
    a_net = a_grav - np.cross(w, w_x_r)
    phi = -U_grav - 0.5 * np.sum(w_x_r**2, axis=1)
    g = np.linalg.norm(a_net, axis=1)
    cos_slope = np.clip(np.sum(-normals * a_net, axis=1) / g, -1.0, 1.0)
    weights = areas / areas.sum()
    return {'midpoints': midpoints, 'normals': normals, 'areas': areas,
            'a_grav': a_grav, 'U_grav': U_grav, 'a_net': a_net, 'phi': phi,
            'slope_deg': np.degrees(np.arccos(cos_slope)),
            'a_normal': np.sum(a_net * normals, axis=1),
            'height': (phi - np.sum(weights * phi)) / np.sum(weights * g)}
