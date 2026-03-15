# <div>
#     <div style="float: left ; margin: 50px ; padding: 20px ; background: rgba(255 , 255 , 255 , 0.7) ; width: 60% ; height: 150px">
#         <div style="position: relative ; top: 50% ; transform: translatey(-10%)">
#             <div style="font-size: xx-large ; font-weight: 900 ; color: rgba(0 , 0 , 0 , 1) ; line-height: 100%">Visualize Adjoint wavefield</div>
#             <div style="font-size: large ; padding-top: 20px ; color: rgba(0 , 0 , 0 , 0.5)">For different misfit functionals</div>
#         </div>
#     </div>
# </div>

# +
# %matplotlib inline

import os

SALVUS_FLOW_SITE_NAME = os.environ.get("SITE_NAME", "local")
# -

import numpy as np
# import csv
# import nibabel as nib
import pathlib
# import pyrietal as pr
import salvus.namespace as sn
import salvus.project as sp
from salvus.project.tools.data_selection import compute_window


# ### MPI Misfit computation

def parallel_misfit(event, project_path, sc_name, mc_name):

    proc = subprocess.run(
        [
            "/home/ines/miniconda3/envs/salvus/bin/python",
            "/home/ines/ruct/fwi_optimal_transport/compute_misfit.py",
            "--project-path",
            project_path,
            "--event",
            event,
            "--sim-config",
            sc_name,
            "--misfit-config",
            mc_name
        ],
        capture_output=True,
    )

    if proc.returncode != 0:
#         print(Fore.RED + "FAILED" + Style.RESET_ALL)
        print(f"Error code: {proc.returncode}")
        
    print(f"Compute misfit for event {event} done.")   


# ### Project Setup

# ### Import Sources and Receivers

# Preview the transducer locations
transducerPositions = np.load("/home/ines/ruct/data/transducerPositions.npy")

# +
# # # #----------------- from Pat for circular sub aperture -----------------

# # Some constants
n_src = transducerPositions.shape[1] 
n_rec = transducerPositions.shape[1] 

# Get all of the coordinates for all sources and receivers
src_coords = np.copy(transducerPositions[:2,:]).T
rec_coords = np.copy(transducerPositions[:2,:]).T


# Initiallize an empty list that we'll use to store the events
events = []

for i, src_coord in enumerate(src_coords):
    # Get the source
    source = sn.simple_config.source.cartesian.ScalarPoint2D(
        x=src_coord[0],
        y=src_coord[1], 
        f=1.0, 
    )

    receivers = [
        sn.simple_config.receiver.cartesian.Point2D(
            x=rec_coord[0], 
            y=rec_coord[1], 
            station_code=str(rec_nr).zfill(4), 
            fields=["phi"]) 
        for rec_nr, rec_coord in enumerate(rec_coords)
    ]

    # Add the sources and receivers as a new event
    events.append(
        sn.Event(
            event_name="event_" + str(i).zfill(4),
            sources=source,
            receivers=receivers
        )
    )

# Attach everything back to the project
#p += sn.EventCollection(events)
# -

# make the domain
domain = sn.domain.dim2.BoxDomain(
    x0=-0.05,
    x1=0.05,
    y0=-0.05,
    y1=0.05,
)
domain.plot(events=events)

# create project
p = sn.Project.from_domain(path="/media/Mike/Users/ines/01_visualize_adjoint", domain=domain, load_if_exists=True)

# +
# p.simulations.get_mesh("01_inversion_manufacturerSTF_it_5__trial_model_0")
# -

# # Attach everything back to the project
p += sn.EventCollection(events)

# ### Setup simulation object

# +
# Custom stf estimated from nearby receiver
stf_filename = pathlib.Path("/home/ines/ruct/prepareFWI/custom_stf_ManufacturerWavelet_BP500kHz3MHz.h5").absolute()
stf = sn.simple_config.stf.Custom(
    filename=str(stf_filename), dataset_name="/stf"
)

stf.plot()
# -

wsc = sn.WaveformSimulationConfiguration(end_time_in_seconds=8.466666666666667e-05)
wsc.physics.wave_equation.courant_number = 0.56
wsc.output.volume_data.fields = ["phi"]
wsc.output.volume_data.filename = "wavefield.h5"
wsc.output.volume_data.format = "hdf5"
wsc.output.volume_data.sampling_interval_in_time_steps = 10

ec = sn.EventConfiguration(
    waveform_simulation_configuration=wsc,
    wavelet=stf,
)

abp = sn.AbsorbingBoundaryParameters(
    reference_velocity=1540.0,
    number_of_wavelengths=5.0,
    reference_frequency=2.443e6,
    free_surface=False
) 

# ### Initial Model

sim_config_name = "initial_homogeneous_model_tensororder2_wfsampling10"

p += sn.SimulationConfiguration(
    name=sim_config_name,
    elements_per_wavelength=1.5,
    tensor_order=2,
    max_frequency_in_hertz=3.8e6,
    model_configuration=sn.ModelConfiguration(
        background_model=sn.model.background.homogeneous.IsotropicAcoustic(
            vp=1540.0, rho=980.0
        )
    ),
    event_configuration=ec,
    absorbing_boundaries=abp,
)

# ## Forward Wavefields

# ### Forward Simulation homogeneous model


p.simulations.launch(
    simulation_configuration=sim_config_name,
    events=p.events.list()[132],
    site_name=SALVUS_FLOW_SITE_NAME,
    ranks_per_job=10, # using GPUs
    store_adjoint_checkpoints=False,
    wall_time_in_seconds_per_job=3600,
)

p.simulations.query(
    simulation_configuration=sim_config_name,
    events=p.events.list()[132],
    block=True,
)

# %connect_info

# +
waveform_data = p.waveforms.get(data_name=sim_config_name, events=p.events.list()[0])

waveform_data[0].plot(component="A", receiver_field="phi")
# -
# ### Comparing the Waveforms: homogeneous prior and observed data

p.viz.nb.waveforms([sim_config_name],"phi")#, "EXTERNAL_DATA:observed_data_BP500kHz3MHz"], "phi")


# ### Define Misfit function

# ### Select only the transmission receivers

# +
def select_data(st, receiver, sources):

    src_loc = sources[0].location
    # Get rid of a few near offset receivers.
    distance = np.linalg.norm(
        np.array(receiver.location) - np.array(src_loc)
    )

    # Discard receivers which are closer than a threshold
    MIN_DISTANCE = 0.075
    if distance <= MIN_DISTANCE:
        return {}


    window = compute_window(
        t=st[0].times(),
        window_center=6e-5,
        window_width=4.7e-5,
        sides="both",
        ramp_width=0.000005,
    )
    return {"A": [{"values": window}]}

def select_data_subsetCircularRecs(st, receiver, sources):

    window = compute_window(
        t=st[0].times(),
        window_center=4e-5,
        window_width=3.e-5,
        sides="both",
        ramp_width=0.000005,
    )
    return {"A": [{"values": window}]}

def select_data_reflection(st, receiver, sources):

    src_loc = sources[0].location
    # Get rid of a few near offset receivers.
    distance = np.linalg.norm(
        np.array(receiver.location) - np.array(src_loc)
    )

    # Discard receivers which are closer than a threshold
    MIN_DISTANCE = 0.02
    if distance >= MIN_DISTANCE:
        return {}


    window = compute_window(
        t=st[0].times(),
        window_center=5e-5,
        window_width=4.e-5,
        sides="both",
        ramp_width=0.000005,
    )
    return {"A": [{"values": window}]}

p.add_to_project(
    sn.DataSelectionConfiguration(
        name="reflection_receivers",
        receiver_field="phi",
        data_selection_function=select_data_reflection,
    ),
    overwrite=True
)
# -

p.viz.shotgather(
    data=[
        "EXTERNAL_DATA:observed_data_BP500kHz3MHz",
        "initial_homogeneous_model_tensororder2_wfsampling10",
         ],
    receiver_field="phi",
    data_selection_configuration="reflection_receivers",
    component="A",
    event=p.events.list()[133],
)

p.add_to_project(
    sn.MisfitConfiguration(
        name="got",
        observed_data="EXTERNAL_DATA:observed_data_BP500kHz3MHz",
        misfit_function="graph_space_optimal_transport",
        receiver_field="phi",
        extra_kwargs_misfit_function={
            "p":2,
            "max_expected_time_shift": 5.5e-07 # for noise filtered + BP 500kHz-3MHz data
        },
        # select only transmission receivers
        data_selection_configuration="transmission_receivers",
        max_samples_for_misfit_computation=500
    ),
    overwrite=True
)

p += sn.MisfitConfiguration(
    name="L2",
    observed_data="EXTERNAL_DATA:observed_data_BP500kHz3MHz",
    misfit_function="L2",
    data_selection_configuration="transmission_receivers",
    receiver_field="phi",
)


# +
def rtm(data_synthetic, data_observed, sampling_rate_in_hertz):
    # Cannot be used for an inversion due to the meaningless misfit value.
    # envelope obs data --> Bmode imaging condition
    return 1.0, data_observed


p.add_to_project(
    sn.MisfitConfiguration(
        name="rtm",
        observed_data="EXTERNAL_DATA:observed_data_BP500kHz3MHz",
        misfit_function=rtm,
        receiver_field="phi",
      data_selection_configuration="reflection_receivers",
    ),
    overwrite=True,
)
# -

# ### Compute the Gradients

# +
# p.actions.inversion.compute_gradients(
#     simulation_configuration=sim_config_name,
#     misfit_configuration="got",
#     events=p.events.list()[0],
#     site_name=SALVUS_FLOW_SITE_NAME,
#     ranks_per_job=10,
#     wall_time_in_seconds_per_job=3600,
# )


while not p.actions.inversion.compute_gradients(
    simulation_configuration=sim_config_name,
    misfit_configuration="rtm",
    events=p.events.list()[133],
    site_name=SALVUS_FLOW_SITE_NAME,
    ranks_per_job=10,
    wall_time_in_seconds_per_job=3600,
    delete_dependent_jobs=True,
):
    p.simulations.query(block=True)
# -

p.simulations.query(block=True)

# +
gradient = p.actions.inversion.sum_gradients(
    simulation_configuration=sim_config_name,
    misfit_configuration="rtm",
    events=p.events.list()[134],
)
# mask = np.linalg.norm(gradient.get_element_centroid(), axis=1) < 0.014

# gradient = gradient.apply_element_mask(mask)
gradient


# +
# Save Gradient Meshes
def save_mesh(mesh, folder_name, file_name):
    pathlib.Path(folder_name).mkdir(parents=True, exist_ok=True)
    mesh.write_h5(folder_name + "/" + file_name + ".h5")

grad_folder_name = "/gradients_rtm"
project_name = "/media/Mike/Users/ines/01_visualize_adjoint"
save_mesh(gradient, project_name + grad_folder_name, "gradients")
# -

# ## Adjoint Wavefields

# ### Set up misfit config

p.misfits.compute_adjoint_source(
    simulation_configuration=sim_config_name,
    misfit_configuration="rtm",
    events=p.events.list()[133],
)

# ### Get the adjoint sources

adjoint_files = p.simulations.get_adjoint_input_files(
    simulation_configuration=sim_config_name,
    misfit_configuration="rtm",
    wavefield_compression=sn.WavefieldCompression(1),
    events=p.events.list()[133],
    site_name=SALVUS_FLOW_SITE_NAME,
    ranks_per_job=10,
)
adjoint_source_path = adjoint_files[0][0].adjoint.point_source_block.filename

# +
import h5py
import salvus.flow.simple_config as sc

# adjoint_source_path = "adjoint_source.h5"

with h5py.File(adjoint_source_path, "r") as f:
    adjoint_stfs = f["adjoint_sources/stf"][:, 0, :]
    adjoint_coords = f["adjoint_sources/coordinates"][:, :]
    start_time_in_seconds = f["adjoint_sources"].attrs["start_time_in_seconds"]
    sampling_rate_in_hertz = f["adjoint_sources"].attrs["sampling_rate_in_hertz"]
    
custom_stfs = []
for adjoint_stf in adjoint_stfs:
    custom_stfs.append(
        sc.stf.Custom.from_array(
            array=np.flip(adjoint_stf),
            sampling_rate_in_hertz=sampling_rate_in_hertz,
            start_time_in_seconds=start_time_in_seconds
        )
    )
# -

adjoint_sources = []
for coords in adjoint_coords:
    adjoint_sources.append(
        sc.source.cartesian.ScalarPoint2D(
            x=coords[0],
            y=coords[1],
            f=1.0
        )
    )

# +
# p.viz.nb.waveforms([true_model, prior_model], "phi")
# -

# receiver directly opposite to source
custom_stfs[0].plot()

# +
# adjoint_sources
# -

# ### Set up the events

wsc = sn.WaveformSimulationConfiguration(end_time_in_seconds=8.466666666666667e-05)
wsc.physics.wave_equation.courant_number = 0.56
wsc.output.volume_data.fields = ["phi"]
wsc.output.volume_data.filename = "wavefield.h5"
wsc.output.volume_data.format = "hdf5"
wsc.output.volume_data.sampling_interval_in_time_steps = 10

ec = sn.EventConfiguration(
    waveform_simulation_configuration=wsc,
    wavelet=custom_stfs
)

p += sn.Event(
    event_name="adjoint_source_rtm_src128_wfsampling10",
    sources=adjoint_sources
)

# ### Run the simulation

p.add_to_project(
    sp.configuration.simulation_configuration.UnstructuredMeshSimulationConfiguration(
        name="adjoint_wavefield_rtm_src128_wfsampling10",
        unstructured_mesh=p.simulations.get_mesh(sim_config_name),
#         elements_per_wavelength=2,
#         tensor_order=2,
#         max_frequency_in_hertz=3.8e6,
#         model_configuration=sn.ModelConfiguration(
#         background_model=sn.model.background.homogeneous.IsotropicAcoustic(
#             vp=1540.0, rho=980.0
#             )
#         ),
        event_configuration=ec,
    ),
    overwrite=True,
)

p.simulations.launch(
    simulation_configuration="adjoint_wavefield_rtm_src128_wfsampling10",
    events="adjoint_source_rtm_src128_wfsampling10",
    site_name=SALVUS_FLOW_SITE_NAME,
    ranks_per_job=10,
    wall_time_in_seconds_per_job=3600,
#     derived_job_config=sn.WavefieldCompression(
#         forward_wavefield_sampling_interval=1
#     )
    extra_output_configuration={
        "volume_data": {
            "sampling_interval_in_time_steps": 10,
            "fields": ["phi"],
        }
    }
)

p.simulations.query(
    simulation_configuration="adjoint_wavefield_rtm_src128_wfsampling10",
    events="adjoint_source_rtm_src128_wfsampling10",
    block=True,
    get_all_outputs=True,
)

p.simulations.query(block=True)

p.simulations.get_remote_output_directory(
    simulation_configuration="adjoint_wavefield_rtm_src128_wfsampling10",
    event="adjoint_source_rtm_src128_wfsampling10"
)

# ## Wavefield Post-Processing

# ### Import the wavefields

import numpy as np
import h5py
# import pyrietal
from tqdm import tqdm
import salvus.mesh.unstructured_mesh

# adjoint_path_adjoint = "/media/Mike/Users/ines/01_visualize_adjoint/EVENTS/adjoint_source_1/WAVEFORM_DATA/INTERNAL/ed/1a/b1ce81615c86"
# adjoint_path_adjoint_L2 = "/media/Mike/Users/ines/01_visualize_adjoint/EVENTS/adjoint_source_L2_src128/WAVEFORM_DATA/INTERNAL/e2/18/5c77b074cd86/"
adjoint_path_adjoint_opt = "/media/Mike/Users/ines/01_visualize_adjoint/EVENTS/adjoint_source_rtm_src128_wfsampling10/WAVEFORM_DATA/INTERNAL/e6/56/31e22d8c7aad"
forward_path_forward = "/media/Mike/Users/ines/01_visualize_adjoint/EVENTS/event_0128/WAVEFORM_DATA/INTERNAL/07/06/614bfe40128b"

# +
# Import the wavefield information

with h5py.File(forward_path_forward + "/wavefield.h5", "r") as f:
    forward_wavefield = f["volume/phi"][:, :, :, :]
    forward_connectivity = f["connectivity_ACOUSTIC"][:, :]
    forward_coords = f["coordinates_ACOUSTIC"][:, :, :]

with h5py.File(adjoint_path_adjoint_opt + "/volume_data_output.h5", "r") as f:
    adjoint_wavefield = f["volume/phi"][:, :, :, :]
    adjoint_connectivity = f["connectivity_ACOUSTIC"][:, :]
    adjoint_coords = f["coordinates_ACOUSTIC"][:, :, :]

# pyrietal.utils.print_HDF5_tree("250kHz_adjoint_wavefield_V1/adjoint_wavefield/output.h5")

# +
# Get the mesh connectivity
unique_forward_coords, inds = np.unique(
    forward_coords.reshape([forward_coords.shape[0] * forward_coords.shape[1], 2]), axis=0,
    return_inverse=True
)
forward_inds = inds.reshape(forward_coords.shape[0:2])

unique_adjoint_coords, inds = np.unique(
    adjoint_coords.reshape([adjoint_coords.shape[0] * adjoint_coords.shape[1], 2]), axis=0,
    return_inverse=True
)
adjoint_inds = inds.reshape(adjoint_coords.shape[0:2])
# -

# ## Get a map for the elemental fields between the two meshes

# ### Run

n_ele = adjoint_inds.shape[0]
forward_to_adjoint_map = np.zeros(n_ele, dtype=int)
for ele in tqdm(range(n_ele)):
    forward_to_adjoint_map[ele] = np.where(forward_inds == adjoint_inds[ele, :])[0][0]

np.save(
    "data/foward_to_adjoint_map_rtm_src128_wfsampling10.npy",
    forward_to_adjoint_map
)

# # ***** Continue on local machine from here on due to memory consytraints for jupyter on workstation *****

# ### Load

forward_to_adjoint_map = np.load("data/foward_to_adjoint_map.npy")

# ## Construct the meshes

forward_mesh = salvus.mesh.unstructured_mesh.UnstructuredMesh(
    points=unique_forward_coords,
    connectivity=forward_inds
)
adjoint_mesh = salvus.mesh.unstructured_mesh.UnstructuredMesh(
    points=unique_adjoint_coords,
    connectivity=adjoint_inds
)
forward_mesh.attach_field("forward", forward_wavefield[50, :, 0, 0:25])
adjoint_mesh.attach_field("adjoint", adjoint_wavefield[50, :, 0, 0:25])

np.all(forward_mesh.connectivity==adjoint_mesh.connectivity)

adjoint_mesh = salvus.mesh.unstructured_mesh.UnstructuredMesh(
    points=unique_adjoint_coords,
    connectivity=adjoint_inds
)
forward_mesh = adjoint_mesh.copy()
forward_mesh.attach_field("forward", forward_wavefield[50, forward_to_adjoint_map, 0, 0:25])
adjoint_mesh.attach_field("adjoint", adjoint_wavefield[50, :, 0, 0:25])

# +
mesh = salvus.mesh.unstructured_mesh.UnstructuredMesh(
    points=unique_adjoint_coords,
    connectivity=adjoint_inds
)

# Slice 50 as an example
mesh.attach_field("forward", forward_wavefield[50, forward_to_adjoint_map, 0, 0:25])
mesh.attach_field("adjoint", adjoint_wavefield[50, :, 0, 0:25])
# -

# ## Compute the gradients

# +
gradient = np.zeros([135, 276675, 1, 32],float)
n_time_slices = forward_wavefield.shape[0]
forward_inds = np.arange(0, n_time_slices)
reverse_inds = np.flip(forward_inds)

for i in range(n_time_slices):
#     iter_forward = forward_wavefield[reverse_inds[i], forward_to_adjoint_map, 0, 0:25]
#     iter_adjoint = adjoint_wavefield[forward_inds[i], :, 0, 0:25]
    gradient[i, :, 0, :] = (
        forward_wavefield[reverse_inds[i], forward_to_adjoint_map, 0, :] * adjoint_wavefield[forward_inds[i], :, 0, :]
    )
    if i > 0:
        gradient[i, :, 0, :] += gradient[i-1, :, 0, :]
# -

reverse_inds.shape

with h5py.File("/Users/inesulrich/Documents/RUCT/wavefield_visualization/visualize_forward-adjoint/gradient/volume_data_output.h5", "r+") as f:
    f["volume/phi"][:, :, :, :] = gradient[:, :, :, :]

# # Temp

import salvus.mesh.tools.transforms
m2m = salvus.mesh.tools.transforms.interpolate_mesh_to_mesh(
    forward_mesh,
    adjoint_mesh,
    False,
    False
)

pyrietal.utils.print_HDF5_tree("250kHz_adjoint_wavefield/wavefields/forward_wavefield/volume_data_output.h5")

pyrietal.utils.print_HDF5_tree("250kHz_adjoint_wavefield/wavefields/adjoint_wavefield/volume_data_output.h5")

# +
gradient = np.zeros_like(forward_wavefield, dtype=float)

n_time_slices = forward_wavefield.shape[0]
forward_inds = np.arange(0, n_time_slices)
reverse_inds = np.flip(forward_inds)

for i in range(n_time_slices):
    gradient[i, :, 0, :] += (
        forward_wavefield[reverse_inds[i], :, 0, :] * adjoint_wavefield[forward_inds[i], :, 0, :]
    )

# +
# unique_forward_connectivity = np.zeros(forward_coords.shape[0:2])
# for i, coord in enumerate(tqdm(unique_forward_coords)):
#     inds = np.where(np.all(forward_coords == coord, axis=-1))
# #     inds = np.where(np.prod(forward_coords == coord, axis=-1))
#     unique_forward_connectivity[inds[0], inds[1]] = i
# -

#  
