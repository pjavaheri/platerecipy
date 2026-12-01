"""
File brief
----------
`io.py`

Module for input/output functions.

This is a part of `platerecipy` package. For license and citation, please
refer to the main repository:
[github.com/pjavaheri/platerecipy](github.com/pjavaheri/platerecipy)

Author(s): 
Pejvak Javaheri; [pejvak.javaheri@mail.utoronto.ca](mailto:pejvak.javaheri@mail.utoronto.ca)
"""


import logging
log = logging.getLogger(__name__)

from . import _INT, __version__
from .model import PlateModel
from .grid import SphericalGrid, PartialSphericalGrid, CustomGrid

from scipy.io import savemat
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np


import pyvista as pv


from scipy.spatial import cKDTree

def _gen_grid_for_plots(model : PlateModel):
    log.info("Interpolating field values for plotting purposes ...")
    grid            = model.grid
    
    k = 6
    #eps = 1e-6
    near_thresh = 1e-8 * grid.r / np.sqrt(grid.xs.size)

    plate_IDs       = model.plate_IDs.ravel()
    ID_probs        = model.ID_probs.ravel()
    stacked_field   = model.stacked_field.ravel()

    plot_thetas, plot_phis = np.meshgrid(
        np.linspace(grid.thetas.min(), grid.thetas.max(), int(np.sqrt(grid.thetas.size/2))),
        np.linspace(grid.phis.min(), grid.phis.max(), int(np.sqrt(2*grid.phis.size))),
        indexing='ij'
    )

    plot_xs = grid.r*np.sin(plot_thetas)*np.cos(plot_phis)
    plot_ys = grid.r*np.sin(plot_thetas)*np.sin(plot_phis)
    plot_zs = grid.r*np.cos(plot_thetas)

    grid_cart_mat = np.vstack([
        grid.xs.ravel(), 
        grid.ys.ravel(), 
        grid.zs.ravel(),
    ]).T

    cart_mat = np.vstack([
        plot_xs.ravel(), 
        plot_ys.ravel(), 
        plot_zs.ravel(),
    ]).T

    grid_kdtree = cKDTree(grid_cart_mat)
    grid_neigh_dists, grid_neighs = grid_kdtree.query(cart_mat, k=k)

    neigh_vals_plate_IDs        = plate_IDs[grid_neighs]
    neigh_vals_ID_probs         = ID_probs[grid_neighs]
    neigh_vals_stacked_field    = stacked_field[grid_neighs]

    neighs = grid_cart_mat[grid_neighs]

    # no LSQ required for integer values
    plot_plate_IDs =  neigh_vals_plate_IDs[:, 0]
    
    # generating the tangent space
    theta_hats = np.vstack([
        np.cos(plot_thetas.ravel())*np.cos(plot_phis.ravel()),
        np.cos(plot_thetas.ravel())*np.sin(plot_phis.ravel()),
        -np.sin(plot_thetas.ravel())
    ]).T
    phi_hats = np.vstack([
        -np.sin(plot_phis.ravel()),
        np.cos(plot_phis.ravel()),
        np.zeros_like(plot_thetas.ravel())
    ]).T

    ps = np.array([
        neighs[:, i, :] - cart_mat[:, :] \
            for i in range(k)
    ])
    xs = np.array([np.vecdot(ps[i], theta_hats, axis=1) for i in range(k)])
    ys = np.array([np.vecdot(ps[i], phi_hats, axis=1) for i in range(k)])
    G = np.array([
        [np.ones_like(xs[i]), xs[i], ys[i]] for i in range(k)
    ])
    G = np.transpose(G, [2, 0, 1])
    GT = np.transpose(G, [0, 2, 1])
    GTG = GT@G
    #frob_norm_GTG = np.linalg.norm(GTG, ord='fro', axis=(1, 2))
    #GTG_scale = frob_norm_GTG / np.sqrt(GTG.size)
    #GTG[:, 0, 0] += eps*GTG_scale
    #GTG[:, 1, 1] += eps*GTG_scale
    #GTG[:, 2, 2] += eps*GTG_scale

    fs = [neigh_vals_ID_probs[:, i] for i in range(k)]
    B = np.vstack([fs[i] for i in range(k)])
    B = np.transpose(B, [1, 0])
    B = B.reshape((B.shape[0], B.shape[1], 1))
    plot_ID_probs = (np.linalg.solve(GTG, GT@B)[:, 0]).ravel()
    plot_ID_probs[
        grid_neigh_dists[:, 0]/grid.r < near_thresh
    ] = fs[0][
        grid_neigh_dists[:, 0]/grid.r < near_thresh
    ]

    fs = [neigh_vals_stacked_field[:, i] for i in range(k)]
    B = np.vstack([fs[i] for i in range(k)])
    B = np.transpose(B, [1, 0])
    B = B.reshape((B.shape[0], B.shape[1], 1))
    plot_stacked_field = (np.linalg.solve(GTG, GT@B)[:, 0]).ravel()
    plot_stacked_field[
        grid_neigh_dists[:, 0]/grid.r < near_thresh
    ] = fs[0][
        grid_neigh_dists[:, 0]/grid.r < near_thresh
    ]
    
    log.info("... done.")
    return plot_thetas, \
            plot_phis, \
            plot_stacked_field.reshape(plot_thetas.shape), \
            plot_plate_IDs.reshape(plot_thetas.shape), \
            plot_ID_probs.reshape(plot_thetas.shape)


def save_as_vtu(
    model               : PlateModel,
    other_fields        = None,
    other_fields_names  = None,
    filename            = 'platerecipy_output.vtu'
):
    """
    Assumes the existance of a mesh object.
    """
    # embedding meta information
    model.grid._mesh['_PLATERECIPY_VERSION_'] = __version__

    if isinstance(model.grid, SphericalGrid):
        mask = np.linspace(0, model.grid.xs.size-1, model.grid.xs.size).reshape(model.grid.xs.shape)
        mask = (mask >= model.grid.xs.shape[1]-1)&(mask<=(model.grid.xs.shape[0]-1)*model.grid.xs.shape[1])
    else:
        mask = np.ones(model.grid.xs.shape, dtype=np.bool)

    if other_fields is not None:
        for i in range(len(other_fields)):
            model.grid._mesh[
                other_fields_names[i]
            ] = other_fields[i][mask]
    
    model.grid._mesh['plate_IDs']       = model.plate_IDs[mask]
    model.grid._mesh['ID_probs']        = model.ID_probs[mask]
    model.grid._mesh['stacked_field']   = model.stacked_field[mask]
    model.grid._mesh['markers']         = model.markers[mask]
    model.grid._mesh.set_active_scalars('plate_IDs')
    model.grid._mesh.save(filename)


def save_as_mat(
    model               : PlateModel,
    other_fields        = None,
    other_fields_names  = None,
    filename            = 'platerecipy_output.mat'
) -> None:
    """
    To save the interpolated model as OCTAVE/MATLAB file.

    Parameters
    ----------
    model : PlateModel,
        An input model whose plates are identified.

    other_fields : list, optional,
        A list of additional fields to be included in the output.

    other_fields_names : list, optional,
        A list of field identifiers corresponding to `other_fields`.
    
    filename : str, default='platerecipy_output.mat'
        Output filename.
    """
    
    data = {
        'plate_IDs'     : model.plate_IDs,
        'stacked_field' : model.stacked_field,
        'ID_probs'      : model.ID_probs,
        'markers'       : model.markers,
        'xs'            : model.grid.xs,
        'ys'            : model.grid.ys,
        'zs'            : model.grid.zs
    }

    if other_fields is not None:
        for i in range(len(other_fields)):
            data[other_fields_names[i]] = other_fields[i]
    
    savemat(
        file_name           = filename,
        mdict               = data,
        appendmat           = True,
        format              = '5',
        long_field_names    = False,
        do_compression      = False,
        oned_as             = 'row',
    )


def save_as_csv(
    model               : PlateModel,
    other_fields        = None,
    other_fields_names  = None,
    map_to_original     = False,
    filename            = 'platerecipy_output.csv'
):
    """
    To save the interpolated model as a CSV file.

    Parameters
    ----------
    model : PlateModel,
        An input model whose plates are identified.

    other_fields : list, optional,
        A list of additional fields to be included in the output.

    other_fields_names : list, optional,
        A list of field identifiers corresponding to `other_fields`.

    map_to_original : bool, default=False
        Whether to map the fields back to the original input data points.
    
    filename : str, default='platerecipy_output.csv'
        Output filename.
    """
    fields_to_write = [model.plate_IDs, model.stacked_field, model.ID_probs, model.markers]
    fields_names_to_write = ['plate_IDs', 'ID_probs', 'stacked_field', 'markers']

    if other_fields is not None:
        for i in range(len(other_fields)):
            fields_to_write.append(other_fields[i])
            fields_names_to_write.append(other_fields_names[i])

    if map_to_original:
        fields_to_write = [
            model.grid.map_to_original_input(f.ravel(), method='tangent-plane') \
                for f in fields_to_write
        ]
        fields_to_write.append(model.grid.original_xs)
        fields_to_write.append(model.grid.original_ys)
        fields_to_write.append(model.grid.original_zs)
        fields_names_to_write += ["original_xs", "original_ys", "original_zs"]
    else:
        fields_to_write = [f.ravel() for f in fields_to_write]
        fields_to_write.append(model.grid.xs.ravel())
        fields_to_write.append(model.grid.ys.ravel())
        fields_to_write.append(model.grid.zs.ravel())
        fields_names_to_write += ["xs", "ys", "zs"]
    
    fmtstr = ""
    for i in range(len(fields_to_write)):
        if fields_to_write[i].dtype == _INT:
            fmtstr += "{" + str(i) + ":d},"
        else:
            fmtstr += "{" + str(i) + ":.7e},"
    fmtstr = fmtstr[:-1] + '\n'

    with open(filename, 'w') as outfile:
        header = ""
        for var in fields_names_to_write:
            header += f"{var},"
        header = header[:-1] + '\n'
        outfile.write(header)
        for i in range(fields_to_write[0].size):
            outfile.write(
                fmtstr.format(
                    *tuple(arr[i] for arr in fields_to_write)
                )
            )



def save_mollweide_projection(
    model       : PlateModel,
    filename    = 'platerecipy_mollweide_output.png'
) -> None:
    """
    To save the model as a Mollweide projection.

    Parameters
    ----------
    model : PlateModel,
        An input model whose plates are identified.
    
    filename : str, default='platerecipy_mollweide_output.png'
        Output filename.
    """
    
    if model.grid.is_planar:
        raise ValueError('Bad input. Cannot generate a mollweide projection for a planar grid.')
    
    if isinstance(model.grid, CustomGrid):
        thetas, phis, stacked_field, plate_IDs, ID_probs = _gen_grid_for_plots(model)
    else:
        thetas          = model.grid.thetas
        phis            = model.grid.phis
        stacked_field   = model.stacked_field
        plate_IDs       = model.plate_IDs
        ID_probs        = model.ID_probs

    with plt.rc_context({
        'mathtext.fontset'  : 'stix', 
        'font.family'       : 'STIXGeneral', 
        'font.size'         : 16
    }):
        fig, axes = plt.subplots(
            3, 1, figsize=(10, 12), subplot_kw={'projection': 'mollweide'}
        )

        # ~~~~~~~~~ for the stacked field ~~~~~~~~~
        ax = axes[0]
        pc = ax.pcolormesh(
            phis, np.pi/2 - thetas, stacked_field, shading='nearest', vmin=0, vmax=1 
        )
        cb = fig.colorbar(pc, ax=ax, orientation="vertical", shrink=0.5)
        cb.set_label("Stacked field")
        ax.set_yticks([-np.pi*5/12, -np.pi/3, -np.pi/4, -np.pi/6, -np.pi/12, 0, np.pi/12, np.pi/6, np.pi/4, np.pi/3, np.pi*5/12])
        ax.set_xticks([-np.pi*5/6,-np.pi/2, -np.pi/4, 0, np.pi/4, np.pi/2, np.pi*5/6])


        # ~~~~~~~~ for the plate IDs ~~~~~~~~~
        ax = axes[1]
        bounds = np.linspace(0.5, plate_IDs.max()+0.5, plate_IDs.max()+1)
        norm = mpl.colors.BoundaryNorm(boundaries=bounds, ncolors=256)
        pc = ax.pcolormesh(
            phis, np.pi/2 - thetas, plate_IDs, shading='nearest',
            cmap='jet', norm=norm
        )

        if plate_IDs.min() == 0:
            # non-conforming regions were identified
            # they will be plotted in black shade
            temp = plate_IDs.copy().astype(float)
            temp[plate_IDs > 0] = float('NaN')
            ax.pcolormesh(
                phis, np.pi/2 - thetas, temp, shading='nearest',
                cmap='Grays', vmin=-1, vmax=0
            )
        
        cb = fig.colorbar(pc, ax=ax, orientation="vertical", shrink=0.5)
        cb.set_label("Plate ID")
        cb.ax.set_yticks(
            [1, plate_IDs.max()], 
            [1, plate_IDs.max()]
        )
        ax.set_yticks([-np.pi*5/12, -np.pi/3, -np.pi/4, -np.pi/6, -np.pi/12, 0, np.pi/12, np.pi/6, np.pi/4, np.pi/3, np.pi*5/12])
        ax.set_xticks([-np.pi*5/6,-np.pi/2, -np.pi/4, 0, np.pi/4, np.pi/2, np.pi*5/6])


        # ~~~~~~~~ for ID probs ~~~~~~~~~~~
        ax = axes[2]
        pc = ax.pcolormesh(
            phis, np.pi/2 - thetas, ID_probs, shading='nearest', 
            cmap='coolwarm', vmin=0, vmax=1 
        )
        cb = fig.colorbar(pc, ax=ax, orientation="vertical", shrink=0.5)
        cb.set_label("Segmentation probability")
        ax.set_yticks([-np.pi*5/12, -np.pi/3, -np.pi/4, -np.pi/6, -np.pi/12, 0, np.pi/12, np.pi/6, np.pi/4, np.pi/3, np.pi*5/12])
        ax.set_xticks([-np.pi*5/6,-np.pi/2, -np.pi/4, 0, np.pi/4, np.pi/2, np.pi*5/6])
        
        fig.tight_layout()
        fig.savefig(filename, dpi=300)
        plt.close()


def save_six_view_angles(
    model       : PlateModel,
    filename    = 'platerecipy_six_angle_output.png'
):
    """
    To save the model viewed in six angles.

    Parameters
    ----------
    model : PlateModel,
        An input model whose plates are identified.
    
    filename : str, default='platerecipy_six_angle_output.png'
        Output filename.
    """
    if type(model.grid) is PartialSphericalGrid:
        raise ValueError('Bad input. Only a full spherical model can have six angle view output.')
    elif isinstance(model.grid, CustomGrid):
        log.warning("For a six view angle image, the grid must represent the entire spherical surface.")
    
    from mpl_toolkits.axes_grid1 import make_axes_locatable


    if isinstance(model.grid, SphericalGrid):
        mask = np.linspace(0, model.grid.xs.size-1, model.grid.xs.size).reshape(model.grid.xs.shape)
        mask = (mask >= model.grid.xs.shape[1]-1)&(mask<=(model.grid.xs.shape[0]-1)*model.grid.xs.shape[1])
    else:
        mask = np.ones(model.grid.xs.shape, dtype=np.bool)

    model.grid._mesh['plate_IDs']       = model.plate_IDs[mask]
    model.grid._mesh['ID_probs']        = model.ID_probs[mask]
    model.grid._mesh['stacked_field']   = model.stacked_field[mask]

    mesh = model.grid._mesh

    with plt.rc_context({
        'mathtext.fontset'  : 'stix', 
        'font.family'       : 'STIXGeneral', 
        'font.size'         : 16
    }):
        fig, axes = plt.subplots(6, 3, figsize=(9, 18))

        camera_positions = [
            "xy", "xz", "yz", "yx", "zx", "zy", "iso"
        ]

        axes[0][0].set_title("Stacked field")
        axes[0][1].set_title("Plate ID")
        axes[0][2].set_title("Segmentation probability")

        for i in range(6):
            ax = axes[i][0]
            pl = pv.Plotter(off_screen=True)
            pl.window_size = [800,800]
            pl.add_mesh(mesh, style='surface', line_width=4, cmap='viridis', scalars='stacked_field')
            pl.camera_position = camera_positions[i]
            #pl.show_axes()
            pl.add_axes(
                line_width      = 4,
                cone_radius     = 0.5,
                shaft_length    = 1,
                tip_length      = 0.4,
                ambient         = 0.0,
                label_size      = (0.2, 0.2),
            )
            pl.zoom_camera(1.5)
            pl.remove_scalar_bar()
            if i == 5:
                divider = make_axes_locatable(ax)
                cax = divider.append_axes('bottom', size='5%', pad=0.05)
                #fig.colorbar(im, cax=cax, cmap='coolwarm', orientation='horizontal', norm)
                bounds = np.linspace(0, 1, 10)
                norm = mpl.colors.BoundaryNorm(boundaries=bounds, ncolors=256)
                c = ax.imshow(pl.screenshot(), cmap='viridis', vmin=0, vmax=1)
                cbar = fig.colorbar(c, cax=cax, orientation='horizontal')
                cbar.ax.set_xticks([0, 1])
            else:
                im = ax.imshow(pl.screenshot())
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.spines['top'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['right'].set_visible(False)
            pl.close()
            ax.set_ylabel(f"${camera_positions[i]}$-plane view")
            del pl


        for i in range(6):
            ax = axes[i][1]
            pl = pv.Plotter(off_screen=True)
            pl.window_size = [800, 800]
            pl.add_mesh(mesh, style='surface', line_width=4, cmap='nipy_spectral', scalars='plate_IDs')
            pl.camera_position = camera_positions[i]
            #pl.show_axes()
            pl.add_axes(
                line_width      = 4,
                cone_radius     = 0.5,
                shaft_length    = 1,
                tip_length      = 0.4,
                ambient         = 0.0,
                label_size      = (0.2, 0.2),
            )
            pl.zoom_camera(1.5)
            pl.remove_scalar_bar()
            if i == 5:
                divider = make_axes_locatable(ax)
                cax = divider.append_axes('bottom', size='5%', pad=0.05)
                #fig.colorbar(im, cax=cax, cmap='coolwarm', orientation='horizontal', norm)
                bounds = np.linspace(
                    mesh['plate_IDs'].min(), 
                    mesh['plate_IDs'].max(), 
                    mesh['plate_IDs'].max() - mesh['plate_IDs'].min() + 1
                )
                norm = mpl.colors.BoundaryNorm(boundaries=bounds, ncolors=256)
                c = ax.imshow(pl.screenshot(), cmap='nipy_spectral', norm=norm)
                cbar = fig.colorbar(c, cax=cax, orientation='horizontal')
                cbar.ax.set_xticks([
                    mesh['plate_IDs'].min(), 
                    mesh['plate_IDs'].max()
                ])
            else:
                im = ax.imshow(pl.screenshot())
            ax.set_axis_off()
            pl.close()
            del pl


        for i in range(6):
            ax = axes[i][2]
            pl = pv.Plotter(off_screen=True)
            pl.window_size = [800,800]
            pl.add_mesh(mesh, style='surface', line_width=4, cmap='coolwarm', scalars='ID_probs')
            pl.camera_position = camera_positions[i]
            #pl.show_axes()
            pl.add_axes(
                line_width      = 4,
                cone_radius     = 0.5,
                shaft_length    = 1,
                tip_length      = 0.4,
                ambient         = 0.0,
                label_size      = (0.2, 0.2),
            )
            pl.zoom_camera(1.5)
            pl.remove_scalar_bar()
            if i == 5:
                divider = make_axes_locatable(ax)
                cax = divider.append_axes('bottom', size='5%', pad=0.05)
                #fig.colorbar(im, cax=cax, cmap='coolwarm', orientation='horizontal', norm)
                bounds = np.linspace(0, 1, 10)
                norm = mpl.colors.BoundaryNorm(boundaries=bounds, ncolors=256)
                c = ax.imshow(pl.screenshot(), cmap='coolwarm', vmin=0, vmax=1)
                cbar = fig.colorbar(c, cax=cax, orientation='horizontal')
                cbar.ax.set_xticks([0, 1])
            else:
                im = ax.imshow(pl.screenshot())
                
            ax.set_axis_off()
            pl.close()
            del pl

        fig.tight_layout()
        fig.savefig(filename, dpi=500)
        plt.close()