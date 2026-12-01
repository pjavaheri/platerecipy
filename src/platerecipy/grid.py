"""
File brief
----------
`grid.py`

Module for grid input, output and visualizations.

This is a part of `platerecipy` package. For license and citation, please
refer to the main repository:
[github.com/pjavaheri/platerecipy](github.com/pjavaheri/platerecipy)

Author(s): 
Pejvak Javaheri; [pejvak.javaheri@mail.utoronto.ca](mailto:pejvak.javaheri@mail.utoronto.ca)
"""

import logging
log = logging.getLogger(__name__)

import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
from pathlib import Path

import pyvista as pv

from . import _FLOAT, _INT

# ~~~~~~~~~~~~~~ importing shared libraries ~~~~~~~~~~~~~
import weakref
import os
import sysconfig
import ctypes

module_path        : str  = os.path.dirname(os.path.abspath(__file__))
module_path        : str  = os.path.abspath(os.path.join(module_path, os.pardir))
shared_object_path : str  = os.path.join(
    module_path, 
    "libplaterecipy_grid" + sysconfig.get_config_var('EXT_SUFFIX')
)

log.debug("Loading platerecipy_clib_grid shared library")
"""
A Python access to `clib/grid.h` module.
"""
platerecipy_clib_grid = ctypes.CDLL(shared_object_path)

# ~~~~~~~~~~~~~~~ Grid type identifiers ~~~~~~~~~~~~~~~

# Custom/unknown flat grid
GTYPE_CUSTOM_PLANAR        = -2

# Custom/unknown spherical grid
GTYPE_CUSTOM               = -1

# Flat rectilinear grid
GTYPE_PLANAR               = 0

# Partial rectilinear spherical grid
GTYPE_PARTIAL_SPHERICAL    = 1

# Spherical grid (with wraparound and polar nodes)
GTYPE_SPHERICAL            = 2

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


class Node(ctypes.Structure):
    _fields_ = [
        ("idx", ctypes.c_int32),
        ("npy_idx", ctypes.c_int32),
        ("ord_idx", ctypes.c_int32),
        ("neighs", ctypes.POINTER(ctypes.c_int32)),
        ("edge_lengths", ctypes.POINTER(ctypes.c_double)),
        ("num_neighs", ctypes.c_int32),
    ]


class Map(ctypes.Structure):
    _fields_ = [
        ("nodes", ctypes.POINTER(Node)),
        ("num_nodes", ctypes.c_int32),
        ("num_edges", ctypes.c_int32),
        ("grid_type", ctypes.c_int32),
        ("i_max", ctypes.c_int32),
        ("j_max", ctypes.c_int32),
    ]


# platerecipy_clib_grid.get_node_at() function signature
platerecipy_clib_grid.get_node_at.argtypes = [
    ctypes.POINTER(Map),
    ctypes.c_int32
]
platerecipy_clib_grid.get_node_at.restype = ctypes.POINTER(Node)


# platerecipy_clib_grid.get_neigh_at() function signature
platerecipy_clib_grid.get_neigh_at.argtypes = [
    ctypes.POINTER(Node),
    ctypes.c_int32
]
platerecipy_clib_grid.get_neigh_at.restype = ctypes.c_int32


# platerecipy_clib_grid.set_npy_idx() function signature
platerecipy_clib_grid.set_npy_idx.argtypes = [
    ctypes.POINTER(Map),
    ctypes.POINTER(ctypes.c_int32)
]
platerecipy_clib_grid.set_npy_idx.restype = None


# platerecipy_clib_grid.alloc_map_from_cells() function signature
platerecipy_clib_grid.alloc_map_from_cells.argtypes = [
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int32,
    ctypes.c_int32
]
platerecipy_clib_grid.alloc_map_from_cells.restype = ctypes.POINTER(Map)


# platerecipy_clib_grid.alloc_rect_map() function signature
platerecipy_clib_grid.alloc_rect_map.argtypes = [
    ctypes.c_int32, 
    ctypes.c_int32,
    ctypes.c_int32
]
platerecipy_clib_grid.alloc_rect_map.restype = ctypes.POINTER(Map)


# platerecipy_clib_grid.alloc_sph_map() function signature
platerecipy_clib_grid.alloc_sph_map.argtypes = [
    ctypes.c_int32, 
    ctypes.c_int32
]
platerecipy_clib_grid.alloc_sph_map.restype = ctypes.POINTER(Map)


# platerecipy_clib_grid.set_cartesian_edge_length() function signature
platerecipy_clib_grid.set_cartesian_edge_length.argtypes = [
    ctypes.POINTER(Map),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_double,
]
platerecipy_clib_grid.set_cartesian_edge_length.restype = None


# platerecipy_clib_grid.set_spherical_edge_length() function signature
platerecipy_clib_grid.set_spherical_edge_length.argtypes = [
    ctypes.POINTER(Map),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_double,
]
platerecipy_clib_grid.set_spherical_edge_length.restype = None


# platerecipy_clib_grid.free_map() function signature
platerecipy_clib_grid.free_map.argtypes = [
    ctypes.POINTER(Map)
]
platerecipy_clib_grid.free_map.restype = None


# platerecipy_clib_grid.gen_cells_from_map() function signature
platerecipy_clib_grid.gen_cells_from_map.argtypes = [
    ctypes.POINTER(Map),
    ctypes.POINTER(ctypes.c_int32)
]
platerecipy_clib_grid.gen_cells_from_map.restype = None



# establishing a callback mechanism for enabling logging from c
callback_func_type = ctypes.CFUNCTYPE(None, ctypes.c_char_p)

def _grid_h_c_log(msg):
    log.debug(f"[platerecipy_clib_grid callback]: {msg.decode()}")

_grid_h_callback = callback_func_type(_grid_h_c_log) # not to be removed
platerecipy_clib_grid.set_grid_h_logger(_grid_h_callback)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~



class Grid(object):
    """
    Generic class for a grid structure.
    """
    def __init__(self) -> None:
        '''Construct a generic grid structure.'''
        self._map   = None
        self._mesh  = None
        self._r     = None
        self._xs    = None
        self._ys    = None
        self._zs    = None

        self._is_planar = False
        
        self._finalizer = weakref.finalize(
            self,
            Grid._free_map,
            self._map
        )
    
    def _enforce_data_consistency(self, array: np.ndarray) -> None:
        pass
        

    @property
    def map(self):
        '''Connection map of the grid'''
        return self._map

    @property
    def mesh(self):
        '''Pyvista mesh object for cross-platform io compatibility'''
        return self._mesh

    @property
    def r(self):
        '''Radius (or non-dimensional scaling factor)'''
        return self._r

    @r.setter
    def r(self, value: float):
        self._r = value

    @property
    def xs(self):
        '''2D mesh grid of Cartesian x coordinates'''
        return self._xs
    
    @property
    def ys(self):
        '''2D mesh grid of Cartesian y coordinates'''
        return self._ys
    
    @property
    def zs(self):
        '''2D mesh grid of Cartesian z coordinates'''
        return self._zs
    
    @property
    def is_planar(self):
        '''Whether the grid is planar'''
        return self._is_planar

    # deconstructor functions:
    @staticmethod
    def _free_map(map_ptr):
        if map_ptr is not None:
            log.debug("Deallocating Map struct")
            platerecipy_clib_grid.free_map(map_ptr)
    
    def __exit__(self, exc_type, exc, tb) -> None:
        self._finalizer()

    def __del__(self) -> None:
        self._finalizer()    


class CustomGrid(Grid):
    """
    Custom grid for the full sphere, defined by an input vtu file.
    """
    def __init__(
        self,
        surface_vtu_adr: str | Path,
        extract_spherical_surface = False,
        surface_mask = None,
    ):
        log.debug('Generating a CustomGrid from input ...')
        Grid.__init__(self)
        vtu_path = Path(surface_vtu_adr)

        if not vtu_path.is_file():
            raise FileNotFoundError(f'{vtu_path} not found.')
        
        self._surface_mask = None
        if extract_spherical_surface:
            # the input vtu file contains the entire volume
            log.warning('Automatically extracting the outer surface of the spherical shell ...')
            whole_sph_mesh = pv.read(vtu_path)
            
            if surface_mask is not None:
                log.warning('... using a binary mask to extract the outer surface of the spherical shell')
                self._surface_mask = surface_mask
                whole_sph_mesh["surface_mask"] = surface_mask.ravel()
                whole_sph_mesh = whole_sph_mesh.threshold(
                    [1, 1],
                    scalars="surface_mask"
                )
                whole_sph_mesh.point_data.remove("surface_mask")
            else:
                whole_sph_mesh["mesh_point_IDs"] = np.arange(whole_sph_mesh.number_of_points)
            
            surface_extract = whole_sph_mesh.extract_surface(algorithm=None)
            connectivity  = surface_extract.connectivity()
            region_IDs = np.unique(connectivity["RegionId"])
            radius = -1
            for region_ID in region_IDs:
                region = connectivity.threshold(
                    [region_ID, region_ID],
                    scalars = "RegionId"
                )
                # allowing for the full spherical volume to be off-centred
                centre = region.points.mean(axis = 0)
                region_radius = (np.linalg.norm(region.points - centre, axis=1)).mean()
                if region_radius > radius:
                    # found a surface that wraps the previous stored region
                    radius = region_radius
                    mesh = region

            if surface_mask is None:
                self._surface_mask = np.isin(whole_sph_mesh["mesh_point_IDs"], mesh["mesh_point_IDs"])
                mesh.point_data.remove("mesh_point_IDs")

            mesh.point_data.remove("RegionId")
            mesh.cell_data.remove("RegionId")
            
            log.warning('... spherical surface extracted.')
        else:
            mesh: pv.UnstructuredGrid = pv.read(vtu_path)
            # assuming the surface is centred:
            # checking to see if planar
            distances_from_origin = np.linalg.norm(mesh.points, axis=1)
            self._is_planar = distances_from_origin.std()/distances_from_origin.mean() > 1e-6
            log.warning(f'... the surface is found to be {"planar" if self._is_planar else "spherical"}')


        self._mesh = mesh
        all_cells = mesh.cells.astype(_INT)
        
        log.debug("Calling alloc_map_from_cells from C")
        self._map = platerecipy_clib_grid.alloc_map_from_cells(
            ctypes.c_int32(mesh.number_of_points),
            all_cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(mesh.cells.size),
            GTYPE_CUSTOM_PLANAR if self._is_planar else GTYPE_CUSTOM
        )

        self._xs = mesh.points[:, 0].astype(_FLOAT)
        self._ys = mesh.points[:, 1].astype(_FLOAT)
        self._zs = mesh.points[:, 2].astype(_FLOAT)

        # _r is the radius assuming that it's spherical; 
        # otherwise it would be used for normalizing distances.
        # To allow for partial spherical structures, we assume (if spherical) the grid is 
        # centred at (0, 0, 0).
        self._r = np.sqrt(self._xs**2 + self._ys**2 + self._zs**2).mean()

        # assigning indices 
        npy_idxs = np.linspace(0, mesh.number_of_points-1, mesh.number_of_points, dtype=_INT)
        log.debug("Calling set_npy_idx from C")
        platerecipy_clib_grid.set_npy_idx(
            self._map,
            npy_idxs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )

        if self._is_planar:
            log.debug("Calling set_cartesian_edge_length from C")
            platerecipy_clib_grid.set_cartesian_edge_length(
                self._map,
                self._xs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._ys.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._zs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_double(self._r)
            )

            self._thetas = None
            self._phis   = None
            
        else:
            log.debug("Calling set_spherical_edge_length from C")
            platerecipy_clib_grid.set_spherical_edge_length(
                self._map,
                self._xs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._ys.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._zs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_double(self._r)
            )
            
            self._thetas = np.arccos(self._zs/self._r)
            self._phis   = np.arctan2(self._ys, self._xs)

        log.debug('... grid created.')
    

    @property
    def surface_mask(self):
        '''Boolean mask for the surface of the spherical volume, otherwise None'''
        return self._surface_mask.copy() if self._surface_mask is not None else None
    
    @property
    def thetas(self):
        '''Array of spherical colatitude coordinates [0, pi], if applicable (otherwise None)'''
        return self._thetas
    
    @property
    def phis(self):
        '''Array of spherical azimuthal coordinates [-pi, pi], if applicable (otherwise None)'''
        return self._phis



class PlanarGrid(Grid):
    """
    Flat uniform rectilinear grid.
    """

    def __init__(
        self,
        original_xs  : np.ndarray,
        original_ys  : np.ndarray,
        x_range      : tuple[float, float],
        y_range      : tuple[float, float],
        x_res        : int | None = None,
        y_res        : int | None = None,    
    ):
        """
        Constructs a flat uniform rectilinear grid structure, spanning  
        [`x_range[0]`,`x_range[1]`] x [`y_range[0]`, `y_range[1]`].
        

        Warning
        -------
        The Cartesian arguments will be the basis upon which the class method
        `interpolate_field()` operates. Inconsistent values will impact the 
        interpolation process.


        Parameters
        ----------
        original_xs : np.ndarray
            array of original input Cartesian x coordinates.

        original_ys : np.ndarray
            array of original input Cartesian y coordinates.
        
        x_range : tuple
            range along the x-axis.
        
        y_range : tuple
            range along the y-axis.
        
        x_res : int, optional
            resolution along the x-axis. 

        y_res : int, optional
            resolution along the y-axis.
        """
        log.debug('Generating a PlanarGrid ...')

        Grid.__init__(self)
        self._r = None 
        self._is_planar = True
        ## the order is x and y

        self.original_xs = original_xs.astype(dtype=_FLOAT, order='C', copy=False)
        self.original_ys = original_ys.astype(dtype=_FLOAT, order='C', copy=False)
        self.original_zs = np.zeros_like(self.original_xs)

        self._x_range = x_range
        self._y_range = y_range

        range_ratio = (x_range[1]-x_range[0])/(y_range[1]-y_range[0])

        if x_res is None:
            x_res = int(np.sqrt(range_ratio * self.original_xs.size))
        
        if y_res is None:
            y_res = int(np.sqrt(self.original_xs.size / range_ratio))
        
        self._x_res = x_res
        self._y_res = y_res

        self._xs, self._ys = np.meshgrid(
            np.linspace(
                self._x_range[0], 
                self._x_range[1], 
                self._x_res, dtype=_FLOAT
            ),
            np.linspace(
                self._y_range[0], 
                self._y_range[1], 
                self._y_res, dtype=_FLOAT
            ),
            indexing='ij'
        )
        self._zs = np.zeros_like(self._xs)

        # a mere scaling constant
        self._r = np.sqrt(self._xs**2 + self._ys**2 + self._zs**2).mean()

        # generating a simple rectangular grid
        log.debug("Calling alloc_rect_map from C")
        self._map = platerecipy_clib_grid.alloc_rect_map(
            ctypes.c_int32(self._x_res),
            ctypes.c_int32(self._y_res),
            ctypes.c_int32(GTYPE_PLANAR)
        )
        # assigning indices 
        npy_idxs = np.linspace(0, self._xs.size-1, self._xs.size, dtype=_INT)
        log.debug("Calling set_npy_idx from C")
        platerecipy_clib_grid.set_npy_idx(
            self._map,
            npy_idxs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )

        # generating a pyvista mesh
        points = np.vstack([self._xs.ravel(), self._ys.ravel(), self._zs.ravel()]).T
        cells = np.zeros(5*(x_res-1)*(y_res-1), dtype=_INT)
        log.debug("Calling gen_cells_from_map from C")
        platerecipy_clib_grid.gen_cells_from_map(
            self._map, 
            cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )
        cell_types = np.array([pv.CellType.QUAD for _ in range((x_res-1)*(y_res-1))])
        self._mesh = pv.UnstructuredGrid(cells, cell_types, points)

        log.debug("Calling set_cartesian_edge_length from C")
        platerecipy_clib_grid.set_cartesian_edge_length(
            self._map,
            self._xs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._ys.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._zs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(self._r)
        )

        log.debug('... grid created.')


    def __str__(self):
        return f'A PlanarGrid object with\nx_range={self._x_range}\ny_range={self._y_range}\nx_res={self._x_res}\ny_res={self._y_res}\nr={self._r:5.3e}\n'


    @property
    def x_range(self) -> tuple[float, float]:
        '''Extent along the x-axis'''
        return self._x_range

    
    @property
    def y_range(self) -> tuple[float, float]:
        '''Extent along the y-axis'''
        return self._y_range
    

    @property
    def x_res(self) -> int:
        '''Resolution (number of nodes) along the x-axis'''
        return self._x_res

    
    @property
    def y_res(self) -> int:
        '''Resolution (number of nodes) along the y-axis'''
        return self._y_res
    
    

    
    def interpolate_field(
        self,
        field           : np.ndarray,
        take_log        = False,
        **method_kwargs
    ) -> np.ndarray:
        """
        Interpolates the input field to the grid objects nodes.

        Parameters
        ----------
        field : np.ndarray
            array corresponding to the original Cartesian coordinate inputs.
        
        take_log : bool, False
            whether to perform the interpolation on the log space (suitable for
            fields that vary by orders of magnitude), default = False.
        
        method_kwargs : dict, optional
            Not applicable to this class and retained for consistancy.

        
        Returns
        -------
        np.ndarray
        """
        log.debug('Interpolating the data to a uniform planar grid ...')


        field = field.ravel().astype(dtype=_FLOAT, order='C', copy=False)

        # checking if interpolation needs to occur on the log space
        if take_log:
            field = np.log(field)

        # this will leave the boundary (out of the convex hull) as NaNs
        grid_linear = griddata(
            (self.original_xs, self.original_ys), 
            field, 
            (self._xs, self._ys), 
            method='linear'
        )

        # replacing NaNs with closest values
        grid_nearest = griddata(
            (self.original_xs, self.original_ys), 
            field, 
            (self._xs, self._ys), 
            method='nearest'
        )

        grid_linear[np.isnan(grid_linear)] = grid_nearest[np.isnan(grid_linear)]

        # returning to original space
        if take_log:
            gridded_field = np.exp(grid_linear).astype(dtype=_FLOAT, order='C', copy=False)
        else:
            gridded_field = grid_linear.astype(dtype=_FLOAT, order='C', copy=False)
        
        log.debug('... interpolation done.')
        return gridded_field
    

    def map_to_original_input(
        self,
        field       : np.ndarray,
        take_log    = False,
        **method_kwargs
    ) -> np.ndarray:
        """
        Maps the gridded field back to the original input format by interpolating 
        the nodes using the nearest method.

        Parameters
        ----------
        field : np.ndarray,
            array corresponding to the original Cartesian coordinate inputs.

        take_log : bool, False,
            whether to perform the interpolation on the log space (suitable for
            fields that vary by orders of magnitude), default = False.
        
        method_kwargs : dict, optional
            Not applicable to this class and retained for consistancy.
        
        
        Returns
        -------
        np.ndarray
        """
        log.debug('Interpolating fields back to the original input array')

        field = field.ravel()

        # checking if interpolation needs to occur on the log space
        if take_log:
            field = np.log(field)

        # by default the nearest method is used for the points
        # outside the convex hull and an integer field (e.g., plate ID)
        org_nearest = griddata(
            (self._xs.ravel(), self._ys.ravel()),
            field.ravel(),  
            (self.original_xs, self.original_ys), 
            method='nearest'
        )

        if field.dtype == _INT:
            org_order = org_nearest.astype(_INT)
        else:
            # a float field will be interpolated linearly within
            # the convex hull
            org_linear = griddata(
                (self._xs.ravel(), self._ys.ravel()),
                field.ravel(),  
                (self.original_xs, self.original_ys), 
                method='linear'
            )
            org_linear[np.isnan(org_linear)] = org_nearest[np.isnan(org_linear)]
            org_order = org_linear
        
        if take_log:
            org_order = np.exp(org_order)

        return org_order  


class PartialSphericalGrid(Grid):
    """
    Partial uniform spherical grid.
    """

    def __init__(
        self,
        original_xs  : np.ndarray,
        original_ys  : np.ndarray,
        original_zs  : np.ndarray,
        theta_range  : tuple[float, float],
        phi_range    : tuple[float, float],
        theta_res    : int | None = None,
        phi_res      : int | None = None,    
    ):
        """
        Constructs a partial uniform spherical grid structure, spanning  
        [`theta_range[0]`,`theta_range[1]`] x [`phi_range[0]`, `phi_range[1]`].
        
        If `theta_res` and `phi_res` are provided, the resolution will be 
        determined by those values. Alternatively, the resolution close enough 
        to what provided by the Cartesian arguments.

        Warning
        -------
        The Cartesian arguments will be the basis upon which the class method
        `interpolate_field()` operates. Inconsistent values will impact the 
        interpolation process.

        Warning
        -------
        The input requires a range that is increasing in phi. That is, ranges 
        such that cross the -pi/+pi boundary are not acceptable unless the full
        sphere is covered. An examples of unacceptable range is [pi/2, -pi/3].
        Max range for theta: [0, pi]
        Max range for phi: [-pi, pi]

        Parameters
        ----------
        original_xs : np.ndarray
            array of original input Cartesian x coordinates.

        original_ys : np.ndarray
            array of original input Cartesian y coordinates.

        original_zs : np.ndarray
            array of original input Cartesian z coordinates.
        
        theta_range : tuple
            the polar (colatitude) range.
        
        phi_range : tuple
            the azimuthal (longitude) range.
        
        theta_res : int, optional
            polar (colatitude) resolution. 

        phi_res : int, optional
            azimuthal (longitude) resolution.
        """
        log.debug('Generating a PartialSphericalGrid ...')

        Grid.__init__(self)
        self._r = None
        ## the order is colatitude (theta) and azimuth (phi)

        self.original_xs = original_xs.astype(dtype=_FLOAT, order='C', copy=False)
        self.original_ys = original_ys.astype(dtype=_FLOAT, order='C', copy=False)
        self.original_zs = original_zs.astype(dtype=_FLOAT, order='C', copy=False)

        self._theta_range = theta_range
        self._phi_range   = phi_range

        range_ratio = (phi_range[1]-phi_range[0])/(theta_range[1]-theta_range[0])

        if phi_res is None:
            # number of grid points along the azimuth
            phi_res = int(np.sqrt(range_ratio * self.original_xs.size))
        
        if theta_res is None:
            # number of grid points along the colatitude
            theta_res = int(np.sqrt(self.original_xs.size / range_ratio))
        
        self._theta_res = theta_res
        self._phi_res   = phi_res

        self.original_rs     = np.sqrt(
            self.original_xs**2 + self.original_ys**2 + self.original_zs**2
        )
        self.original_thetas = np.arccos(self.original_zs/self.original_rs)
        self.original_phis   = np.arctan2(self.original_ys, self.original_xs)
        
        self.original_points_in_theta_phi = np.vstack(
            [
                self.original_thetas.ravel(), self.original_phis.ravel() # flatten instead?
            ]
        ).T

        # thetas are inclusive
        self._mercator_thetas = np.linspace(
            self._theta_range[0], 
            self._theta_range[1], 
            self._theta_res, dtype=_FLOAT
        )
        # phis are inclusive (only here if partial spherical grid)
        self._mercator_phis = np.linspace(
            self._phi_range[0], 
            self._phi_range[1], 
            self._phi_res, dtype=_FLOAT
        )
        self._thetas, self._phis = np.meshgrid(
            self._mercator_thetas, 
            self._mercator_phis, # there is an issue here. incorrect phi
            indexing='ij'
        )

        self._r = self.original_rs.mean()

        self._xs = self._r*np.sin(self._thetas)*np.cos(self._phis)
        self._ys = self._r*np.sin(self._thetas)*np.sin(self._phis)
        self._zs = self._r*np.cos(self._thetas)

        # generating a simple rectangular grid
        log.debug("Calling alloc_rect_map from C")
        self._map = platerecipy_clib_grid.alloc_rect_map(
            ctypes.c_int32(self._theta_res),
            ctypes.c_int32(self._phi_res),
            ctypes.c_int32(GTYPE_PARTIAL_SPHERICAL)
        )
        # assigning indices 
        npy_idxs = np.linspace(0, self._xs.size-1, self._xs.size, dtype=_INT)
        log.debug("Calling set_npy_idx from C")
        platerecipy_clib_grid.set_npy_idx(
            self._map,
            npy_idxs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )

        log.debug("Calling set_spherical_edge_length from C")
        platerecipy_clib_grid.set_spherical_edge_length(
            self._map,
            self._xs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._ys.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._zs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(self._r)
        )

        # generating a pyvista mesh
        points = np.vstack([self._xs.ravel(), self._ys.ravel(), self._zs.ravel()]).T
        cells = np.zeros(5*(theta_res-1)*(phi_res-1), dtype=_INT)
        log.debug("Calling gen_cells_from_map from C")
        platerecipy_clib_grid.gen_cells_from_map(
            self._map, 
            cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )
        cell_types = np.array([pv.CellType.QUAD for _ in range((theta_res-1)*(phi_res-1))])
        self._mesh = pv.UnstructuredGrid(cells, cell_types, points)

        log.debug('... grid created.')
    

    @property
    def theta_range(self) -> tuple[float, float]:
        '''Range of theta (polar angle)'''
        return self._theta_range


    @property
    def phi_range(self) -> tuple[float, float]:
        '''Range of phi (azimuthal angle)'''
        return self._phi_range
    

    @property
    def theta_res(self) -> int:
        '''Resolution (number of nodes) along theta (polar angle)'''
        return self._theta_range
    

    @property
    def phi_res(self) -> int:
        '''Resolution (number of nodes) along phi (azimuthal angle)'''
        return self._phi_range
    

    @property
    def thetas(self):
        '''2D grid of spherical colatitude coordinates [0, pi]'''
        return self._thetas
    

    @property
    def phis(self):
        '''2D grid of spherical azimuthal coordinates [-pi, pi]'''
        return self._phis


    def __str__(self):
        return f'A PartialSphericalGrid object with\ntheta_range={self._theta_range}\nphi_range={self._phi_range}\ntheta_res={self._theta_res}\nphi_res={self._phi_res}\nr={self._r:5.3e}\n'


    def interpolate_field(
        self,
        field           : np.ndarray,
        take_log        = False,
        method          = "tangent-plane", #"lat-lon", #"lat-lon" or "tangent-plane",
        **method_kwargs
    ) -> np.ndarray:
        """
        Interpolates the input field to the grid objects nodes.

        Parameters
        ----------
        field : np.ndarray
            array corresponding to the original Cartesian coordinate inputs.
        
        take_log : bool, False
            whether to perform the interpolation on the log space (suitable for
            fields that vary by orders of magnitude), default = False.
        
        method : str, default = "tangent-plane"
            Whether to interpolate on the lat-lon space or to interpolate the 
            data points linearly on the tangent plane. Options: "lat-lon" or "tangent-plane"
        
        method_kwargs : dict, optional
            Additional arguments for `method = "tangent-plane"`. Namely, `k`, `eps`, 
            `force_eps`, and `near_thresh`.
        
        Note
        ----
        `method = "tangent-plane"` is recommended for speed and accuracy.
        
        Returns
        -------
        np.ndarray
        """
        log.debug('Interpolating the data to a uniform spherical grid ...')


        field = field.ravel().astype(dtype=_FLOAT, order='C', copy=False)

        # checking if interpolation needs to occur on the log space
        if take_log:
            field = np.log(field)

        
        if method == "tangent-plane":
            log.debug('... tangent linear interpolation using an LSQ fit to the closest neighbors')

            # loading defaults
            if not 'k' in method_kwargs.keys():
                method_kwargs['k'] = 5
            
            if not 'eps' in method_kwargs.keys():
                method_kwargs['eps'] = 1e-6
            
            if not 'force_eps' in method_kwargs.keys():
                method_kwargs['force_eps'] = False
            
            if not 'near_thresh' in method_kwargs.keys():
                method_kwargs['near_thresh'] = 1e-8 * self.r / np.sqrt(self.xs.size)
            
            if not hasattr(self, '_original_cart_mat'):
                self._original_cart_mat = np.vstack([
                    self.original_xs.ravel(), 
                    self.original_ys.ravel(), 
                    self.original_zs.ravel(),
                ]).T
            
            if not hasattr(self, '_cart_mat'):
                self._cart_mat = np.vstack([
                    self.xs.ravel(), 
                    self.ys.ravel(), 
                    self.zs.ravel(),
                ]).T
            
            # constructing a similarity tree
            if not hasattr(self, '_original_kdtree'):
                log.debug('... constructing a similarity tree')
                self._original_kdtree = cKDTree(self._original_cart_mat)
            
            log.debug('... querying the tree for near neighbors')
            self._original_neigh_dists, self._original_neighs = \
                self._original_kdtree.query(self._cart_mat, k=method_kwargs['k'])

            neighs     = self._original_cart_mat[self._original_neighs]
            neigh_vals = field[self._original_neighs]            

            # unit vectors on the surface
            #r_hats = self._original_cart_mat / self.r
            theta_hats = np.vstack([
                np.cos(self.thetas.ravel())*np.cos(self.phis.ravel()),
                np.cos(self.thetas.ravel())*np.sin(self.phis.ravel()),
                -np.sin(self.thetas.ravel())
            ]).T
            phi_hats = np.vstack([
                -np.sin(self.phis.ravel()),
                np.cos(self.phis.ravel()),
                np.zeros_like(self.thetas.ravel())
            ]).T

            # constructing a linear model on the tangent space
            log.debug('... constructing a linear LSQ model on the tangent space')
            ps = np.array([
                neighs[:, i, :] - self._cart_mat[:, :] \
                    for i in range(method_kwargs['k'])
            ])
            fs = [neigh_vals[:, i] for i in range(method_kwargs['k'])]
            xs = np.array([np.vecdot(ps[i], theta_hats, axis=1) for i in range(method_kwargs['k'])])
            ys = np.array([np.vecdot(ps[i], phi_hats, axis=1) for i in range(method_kwargs['k'])])
            G = np.array([
                [np.ones_like(xs[i]), xs[i], ys[i]] for i in range(method_kwargs['k'])
            ])
            G = np.transpose(G, [2, 0, 1])
            GT = np.transpose(G, [0, 2, 1])
            GTG = GT@G

            if method_kwargs['force_eps']:
                log.info("... applying Tikhonov regularization to improve convergence")
                frob_norm_GTG = np.linalg.norm(GTG, ord='fro', axis=(1, 2))
                GTG_scale = frob_norm_GTG / np.sqrt(GTG.size)
                GTG[:, 0, 0] += method_kwargs['eps']*GTG_scale
                GTG[:, 1, 1] += method_kwargs['eps']*GTG_scale
                GTG[:, 2, 2] += method_kwargs['eps']*GTG_scale
            
            B = np.vstack([fs[i] for i in range(method_kwargs['k'])])
            B = np.transpose(B, [1, 0])
            B = B.reshape((B.shape[0], B.shape[1], 1))

            log.debug('... solving all linear LSQ problems together (stacked)')
            try:
                grid_linear = (np.linalg.solve(GTG, GT@B)[:, 0]).ravel() # this may fail
            except np.linalg.LinAlgError:
                log.info("... singular interpolation matrix; applying Tikhonov regularization to improve convergence")
                frob_norm_GTG = np.linalg.norm(GTG, ord='fro', axis=(1, 2))
                GTG_scale = frob_norm_GTG / np.sqrt(GTG.size)
                GTG[:, 0, 0] += method_kwargs['eps']*GTG_scale
                GTG[:, 1, 1] += method_kwargs['eps']*GTG_scale
                GTG[:, 2, 2] += method_kwargs['eps']*GTG_scale
                
                grid_linear = (np.linalg.solve(GTG, GT@B)[:, 0]).ravel()

            # if a point is too close to a gride point, simply use its value
            grid_linear[
                self._original_neigh_dists[:, 0]/self.r < method_kwargs['near_thresh']
            ] = fs[0][
                self._original_neigh_dists[:, 0]/self.r < method_kwargs['near_thresh']
            ]

            grid_linear = grid_linear.reshape(self.xs.shape)
        
        elif method == "lat-lon":
            log.debug('... lat-lon linear interpolation')

            # this will leave the boundary (out of the convex hull) as NaNs
            grid_linear = griddata(
                self.original_points_in_theta_phi, 
                field, 
                (self.thetas, self.phis), 
                method='linear'
            )

            # replacing NaNs with closest values
            grid_nearest = griddata(
                self.original_points_in_theta_phi, 
                field, 
                (self.thetas, self.phis), 
                method='nearest'
            )

            grid_linear[np.isnan(grid_linear)] = grid_nearest[np.isnan(grid_linear)]

        elif method == "triangle":
            log.debug('... tangent linear interpolation using the area weighting of the closest 3 neighbors')
            
            if not hasattr(self, '_original_cart_mat'):
                self._original_cart_mat = np.vstack([
                    self.original_xs.ravel(), 
                    self.original_ys.ravel(), 
                    self.original_zs.ravel(),
                ]).T
            
            if not hasattr(self, '_cart_mat'):
                self._cart_mat = np.vstack([
                    self.xs.ravel(), 
                    self.ys.ravel(), 
                    self.zs.ravel(),
                ]).T
            
            # constructing a similarity tree
            if not hasattr(self, '_original_kdtree'):
                log.debug('... constructing a similarity tree')
                self._original_kdtree = cKDTree(self._original_cart_mat)
            
            log.debug('... querying the tree for near neighbors')
            self._original_neigh_dists, self._original_neighs = \
                self._original_kdtree.query(self._cart_mat, k=3)

            neighs     = self._original_cart_mat[self._original_neighs]
            neigh_vals = field[self._original_neighs]            

            # unit vectors on the surface
            #r_hats = self._original_cart_mat / self.r
            theta_hats = np.vstack([
                np.cos(self.thetas.ravel())*np.cos(self.phis.ravel()),
                np.cos(self.thetas.ravel())*np.sin(self.phis.ravel()),
                -np.sin(self.thetas.ravel())
            ]).T
            phi_hats = np.vstack([
                -np.sin(self.phis.ravel()),
                np.cos(self.phis.ravel()),
                np.zeros_like(self.thetas.ravel())
            ]).T

            # constructing a linear model on the tangent space
            log.debug('... constructing the tangent space')
            ps = np.array([
                neighs[:, i, :] - self._cart_mat[:, :] \
                    for i in range(3)
            ])
            fs = [neigh_vals[:, i] for i in range(3)]
            xs = np.array([np.vecdot(ps[i, :, :], theta_hats, axis=1) for i in range(3)])
            ys = np.array([np.vecdot(ps[i, :, :],   phi_hats, axis=1) for i in range(3)])
            zs = np.zeros_like(xs)
            
            # projected positions
            pps1 = np.vstack([xs[0, :], ys[0, :], zs[0, :]]).T
            pps2 = np.vstack([xs[1, :], ys[1, :], zs[1, :]]).T
            pps3 = np.vstack([xs[2, :], ys[2, :], zs[2, :]]).T

            A1s   = np.linalg.norm(np.cross(pps2, pps3), axis=1) #actually twice the area
            A2s   = np.linalg.norm(np.cross(pps3, pps1), axis=1) #actually twice the area
            A3s   = np.linalg.norm(np.cross(pps1, pps2), axis=1) #actually twice the area
            Atots = A1s + A2s + A3s                              #actually twice the area

            grid_linear  = neigh_vals[:, 0]*A1s + neigh_vals[:, 1]*A2s + neigh_vals[:, 2]*A3s
            grid_linear /= Atots
            grid_linear  = grid_linear.reshape(self.xs.shape)

        
        else:
            raise ValueError("Interpolation method is not recognized.")


        '''
        # forcing boundary conditions by averaging
        if np.abs(self.theta_range[0]) < 1e-3:
            # if close to the north pole
            ##grid_linear[ 0,  :] = np.mean(grid_linear[:,  0])
            pass
        if np.abs(self.theta_range[1] - np.pi) < 1e-3:
            # if close to the south pole
            ##grid_linear[-1,  :] = np.mean(grid_linear[:, -1])
            pass
        if (np.abs(-np.pi - self.phi_range[0]) < 1e-3) \
            and (np.abs(np.pi - self.phi_range[1]) < 1e-3):
            # if azimuthal endpoints are too close to each other
            # this should not happen
            ##grid_linear[ :,  0] = 0.5 * (grid_linear[:, 0] + grid_linear[:, -1])
            ##grid_linear[ :, -1] = grid_linear[:, 0]
            ###log.warning('Azimuthal end points are too close to each other. Please use a full spherical representation instead.')
        '''

        # returning to original space
        if take_log:
            gridded_field = np.exp(grid_linear).astype(dtype=_FLOAT, order='C', copy=False)
        else:
            gridded_field = grid_linear.astype(dtype=_FLOAT, order='C', copy=False)
        
        log.debug('... interpolation done.')
        return gridded_field


    def map_to_original_input(
        self,
        field       : np.ndarray,
        take_log    = False,
        method      = "tangent-plane", #"lat-lon" or "tangent-plane",
        **method_kwargs
    ) -> np.ndarray:
        """
        Maps the spherical field back to the original input format by interpolating 
        the nodes using the nearest method.

        Parameters
        ----------
        field : np.ndarray,
            array corresponding to the original Cartesian coordinate inputs.

        take_log : bool, False,
            whether to perform the interpolation on the log space (suitable for
            fields that vary by orders of magnitude), and makes a substantive
            difference if `method == 'linear'`, default = False.
        
        method : str, default = "tanget-plane"
            Whether to interpolate on the lat-lon space or to interpolate the 
            data points linearly on the tangent plane. Options: "lat-lon" or "tangent-plane"
        
        method_kwargs : dict, optional
            Additional arguments for `method = "tangent-plane"`. Namely, `k`, `eps`, 
            `force_eps` and `near_thresh`.
        
        Note
        ----
        `method = "tangent-plane"` is recommended for speed and accuracy.
        
        Returns
        -------
        np.ndarray
        """
        log.debug('Interpolating fields back to the original input array')

        field = field.ravel()

        # checking if interpolation needs to occur on the log space
        if take_log:
            field = np.log(field)

        if method == "tangent-plane":
            log.debug('... tangent linear interpolation using an LSQ fit to the closest neighbors')

            # loading defaults
            if not 'k' in method_kwargs.keys():
                method_kwargs['k'] = 5
            
            if not 'eps' in method_kwargs.keys():
                method_kwargs['eps'] = 1e-6
            
            if not 'force_eps' in method_kwargs.keys():
                method_kwargs['force_eps'] = False
            
            if not 'near_thresh' in method_kwargs.keys():
                method_kwargs['near_thresh'] = 1e-8 * self.r / np.sqrt(self.xs.size)

            if not hasattr(self, '_original_cart_mat'):
                self._original_cart_mat = np.vstack([
                    self.original_xs.ravel(), 
                    self.original_ys.ravel(), 
                    self.original_zs.ravel(),
                ]).T
            
            if not hasattr(self, '_cart_mat'):
                self._cart_mat = np.vstack([
                    self.xs.ravel(), 
                    self.ys.ravel(), 
                    self.zs.ravel(),
                ]).T
            
            # constructing a similarity tree
            if not hasattr(self, '_kdtree'):
                log.debug('... constructing a similarity tree')
                self._kdtree = cKDTree(self._cart_mat)
            
            log.debug('... querying the tree for near neighbors')
            self._neigh_dists, self._neighs = \
                self._kdtree.query(self._original_cart_mat, k=method_kwargs['k'])
            
            neighs     = self._cart_mat[self._neighs]
            neigh_vals = field[self._neighs] 

            if field.dtype == _INT:
                org_order = neigh_vals[:, 0]
            else:
                # unit vectors on the surface
                #r_hats = self._original_cart_mat / self.r
                theta_hats = np.vstack([
                    np.cos(self.original_thetas.ravel())*np.cos(self.original_phis.ravel()),
                    np.cos(self.original_thetas.ravel())*np.sin(self.original_phis.ravel()),
                    -np.sin(self.original_thetas.ravel())
                ]).T
                phi_hats = np.vstack([
                    -np.sin(self.original_phis.ravel()),
                    np.cos(self.original_phis.ravel()),
                    np.zeros_like(self.original_thetas.ravel())
                ]).T

                # constructing a linear model on the tangent space
                log.debug('... constructing a linear LSQ model on the tangent space')
                ps = np.array([
                    neighs[:, i, :] - self._original_cart_mat[:, :] \
                        for i in range(method_kwargs['k'])
                ])
                fs = [neigh_vals[:, i] for i in range(method_kwargs['k'])]
                xs = np.array([np.vecdot(ps[i], theta_hats, axis=1) for i in range(method_kwargs['k'])])
                ys = np.array([np.vecdot(ps[i], phi_hats, axis=1) for i in range(method_kwargs['k'])])
                G = np.array([
                    [np.ones_like(xs[i]), xs[i], ys[i]] for i in range(method_kwargs['k'])
                ])
                G = np.transpose(G, [2, 0, 1])
                GT = np.transpose(G, [0, 2, 1])
                GTG = GT@G

                if method_kwargs['force_eps']:
                    log.info("... applying Tikhonov regularization to improve convergence")
                    frob_norm_GTG = np.linalg.norm(GTG, ord='fro', axis=(1, 2))
                    GTG_scale = frob_norm_GTG / np.sqrt(GTG.size)
                    GTG[:, 0, 0] += method_kwargs['eps']*GTG_scale
                    GTG[:, 1, 1] += method_kwargs['eps']*GTG_scale
                    GTG[:, 2, 2] += method_kwargs['eps']*GTG_scale
                
                B = np.vstack([fs[i] for i in range(method_kwargs['k'])])
                B = np.transpose(B, [1, 0])
                B = B.reshape((B.shape[0], B.shape[1], 1))

                log.debug('... solving all linear LSQ problems together (stacked)')
                try:
                    org_order = (np.linalg.solve(GTG, GT@B)[:, 0]).ravel() # this may fail
                except np.linalg.LinAlgError:
                    log.info("... singular interpolation matrix; applying Tikhonov regularization to improve convergence")
                    frob_norm_GTG = np.linalg.norm(GTG, ord='fro', axis=(1, 2))
                    GTG_scale = frob_norm_GTG / np.sqrt(GTG.size)
                    GTG[:, 0, 0] += method_kwargs['eps']*GTG_scale
                    GTG[:, 1, 1] += method_kwargs['eps']*GTG_scale
                    GTG[:, 2, 2] += method_kwargs['eps']*GTG_scale

                    org_order = (np.linalg.solve(GTG, GT@B)[:, 0]).ravel()


                # if a point is too close to a gride point, simply use its value
                org_order[
                    self._neigh_dists[:, 0]/self.r < method_kwargs['near_thresh']
                ] = fs[0][
                    self._neigh_dists[:, 0]/self.r < method_kwargs['near_thresh']
                ]
        
        elif method == "lat-lon":
            log.debug('... lat-lon linear interpolation')

            # by default the nearest method is used for the points
            # outside the convex hull and an integer field (e.g., plate ID)
            org_nearest = griddata(
                (self.thetas.ravel(), self.phis.ravel()),
                field.ravel(),  
                self.original_points_in_theta_phi, 
                method='nearest'
            )

            if field.dtype == _INT:
                org_order = org_nearest.astype(_INT)
            else:
                # a float field will be interpolated linearly within
                # the convex hull
                org_linear = griddata(
                    (self.thetas.ravel(), self.phis.ravel()),
                    field.ravel(),  
                    self.original_points_in_theta_phi, 
                    method='linear'
                )
                org_linear[np.isnan(org_linear)] = org_nearest[np.isnan(org_linear)]
                org_order = org_linear        

        else:
            raise ValueError("Interpolation method is not recognized.")



        if take_log:
            org_order = np.exp(org_order).astype(dtype=_FLOAT, order='C', copy=False)
        else:
            org_order = org_order.astype(dtype=_FLOAT, order='C', copy=False)


        log.debug('... interpolation done.')
        return org_order



class SphericalGrid(PartialSphericalGrid):
    """
    Uniform full spherical grid.
    """

    def __init__(
        self,
        original_xs  : np.ndarray,
        original_ys  : np.ndarray,
        original_zs  : np.ndarray,
        theta_res    : float | None = None,
        phi_res      : float | None = None,    
    ):
        """
        Constructs a uniform spherical grid structure. 
        
        If `theta_res` and `phi_res` are provided, the resolution will be 
        determined by those values. Alternatively, the resolution close enough 
        to what provided by the Cartesian arguments.

        Warning
        -------
        The Cartesian arguments will be the basis upon which the class method
        `interpolate_field()` operates. In consistent values will impact the 
        interpolation process.

        Parameters
        ----------
        original_xs : np.ndarray,
            array of original input Cartesian x coordinates.

        original_ys : np.ndarray,
            array of original input Cartesian y coordinates.

        original_zs : np.ndarray,
            array of original input Cartesian z coordinates.
        
        theta_res : int, optional
            polar (colatitude) resolution. 

        phi_res : int, optional
            azimuthal (longitude) resolution.
        """
        log.debug('Generating a SphericalGrid ...')
        Grid.__init__(self)

        theta_range = [0., np.pi]
        phi_range   = [-np.pi, np.pi]

        self._r = None
        ## the order is colatitude (theta) and azimuth (phi)

        self.original_xs = original_xs.astype(dtype=_FLOAT, order='C', copy=False)
        self.original_ys = original_ys.astype(dtype=_FLOAT, order='C', copy=False)
        self.original_zs = original_zs.astype(dtype=_FLOAT, order='C', copy=False)

        self._theta_range = theta_range
        self._phi_range   = phi_range

        range_ratio = (phi_range[1]-phi_range[0])/(theta_range[1]-theta_range[0])

        if phi_res is None:
            # number of grid points along the azimuth
            phi_res = int(np.sqrt(range_ratio * self.original_xs.size))
        
        if theta_res is None:
            # number of grid points along the colatitude
            theta_res = int(np.sqrt(self.original_xs.size / range_ratio))
        
        self._theta_res = theta_res
        self._phi_res   = phi_res

        self.original_rs     = np.sqrt(
            self.original_xs**2 + self.original_ys**2 + self.original_zs**2
        )
        self.original_thetas = np.arccos(self.original_zs/self.original_rs)
        self.original_phis   = np.arctan2(self.original_ys, self.original_xs)
        
        self.original_points_in_theta_phi = np.vstack(
            [
                self.original_thetas.ravel(), self.original_phis.ravel() # flatten instead?
            ]
        ).T

        # thetas are [0, pi] inclusive
        self._mercator_thetas = np.linspace(
            self._theta_range[0], 
            self._theta_range[1], 
            self._theta_res, dtype=_FLOAT
        )
        # phis are [-pi, pi) excluding the end point
        self._mercator_phis = np.linspace(
            self._phi_range[0], 
            self._phi_range[1], 
            self._phi_res, dtype=_FLOAT,
            endpoint=False
        )
        self._thetas, self._phis = np.meshgrid(
            self._mercator_thetas, 
            self._mercator_phis, # there is an issue here. incorrect phi
            indexing='ij'
        )

        self._r = self.original_rs.mean()

        self._xs = self._r*np.sin(self._thetas)*np.cos(self._phis)
        self._ys = self._r*np.sin(self._thetas)*np.sin(self._phis)
        self._zs = self._r*np.cos(self._thetas)

        self._map = platerecipy_clib_grid.alloc_sph_map(
            ctypes.c_int32(self._theta_res),
            ctypes.c_int32(self._phi_res)
        )
        ni, nj = self._xs.shape
        # have to roll because in map, the north pole is the last index
        npy_idxs = np.roll(np.linspace(nj-1, nj*(ni-1), (ni-2)*nj+2, dtype=_INT), -1)
        
        platerecipy_clib_grid.set_npy_idx(
            self._map,
            npy_idxs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )
        
        log.debug("Calling set_spherical_edge_length from C")
        platerecipy_clib_grid.set_spherical_edge_length(
            self._map,
            self._xs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._ys.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._zs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(self._r)
        )

        # generating a pyvista mesh
        points = np.vstack(
            [self._xs.ravel(), self._ys.ravel(), self._zs.ravel()]
        ).T[phi_res-1:phi_res*(theta_res-1)+1, :]
        cells = np.zeros(
            5*(theta_res-3)*(phi_res) + 2*4*(phi_res), 
            dtype=_INT
        )
        log.debug("Calling gen_cells_from_map from C")
        platerecipy_clib_grid.gen_cells_from_map(self._map, cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        cell_types = np.array([
            pv.CellType.QUAD for _ in range((theta_res-3)*(phi_res))
        ] + [
            pv.CellType.TRIANGLE for _ in range((2*phi_res))
        ])
        self._mesh = pv.UnstructuredGrid(cells, cell_types, points)
    

    def __str__(self):
        return f'A SphericalGrid object with:\ntheta_res={self._theta_res}\nphi_res={self._phi_res}\nr={self._r:5.3e}\n'
        

    def _enforce_data_consistency(self, array: np.ndarray):
        array[0, :] = array[0, -1]      # north pole
        #array[:, -1] = array[:, 0]      # wrap-around
        # wraparound column is removed ^^
        array[-1, :] = array[-1, 0]     # south-pole

