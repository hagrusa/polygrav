# polygrav
Compute the gravitational acceleration and potential exterior to an arbitrary polyhedron, based on the formulation by Werner & Scheeres 1996.

This is designed mainly to be compiled as a shared library and then called from a python script. There are no working examples written entirely in c, but it wouldn't be difficult to adapt this code to fit other needs.
## Python tools

`polygrav.py` wraps the library (`calc_polygrav`) and adds vectorised tools that stay fast for
meshes with millions of faces:

- `read_obj`: fast `.obj` reader; `check_mesh`: closed, consistently ordered and outward-facing?
- `mass_properties` (volume, centre of mass, inertia tensor), `j2_coefficient`; these are also
  behind `compute_principal_axes` and `recenter_shape`, and are right for concave shapes
- `calc_polygrav_many`: many field points, optionally over several processes
- `surface_field`: gravity plus spin at every face centre: effective potential, net acceleration,
  slope, its normal component and geopotential height (as in `example/surface_slopes.py`)

The library is loaded from beside `polygrav.py`, or from `$POLYGRAV_LIB` if set. Tests:
`cd test; python test.py; python test_tools.py`.
