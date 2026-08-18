import asyncio
from concurrent.futures import ProcessPoolExecutor
from enum import Enum
from typing import Dict, List
from annotated_types import Len
import matplotlib
import matplotlib.pyplot
import pandas as pd
from semver import process
from koil import unkoil
import numpy as np
from elektro.api.schema import (
    ConnectionKind,
    NetConnectionInput,
    NetStimulatorInput,
    NetSynapseInput,
    Recording,
    SynapseKind,
    Trace,
    create_neuronmodel,
    Experiment,
    NeuronModel,
    Simulation,
    ModelConfigInput,
    StimulusViewInput,
    RecordingViewInput,
    CellInput,
    TopologyInput,
    SectionInput,
    ConnectionInput,
    BiophysicsInput,
    CompartmentInput,
    SectionParamMapInput,
    RecordingKind,
    StimulusKind,
    ModelCollection,
    create_model_collection,
    acreate_experiment,
    ROI,
    create_roi,
    RoiKind,
)
import os
from arkitekt_next import aprogress, easy, register, model, inspect
import yaml
from elektro.neuron.simulate import (
    arun_simulation,
    VRecord,
    CurrentClampStimulus,
    asimulate,
)
from from_excel import load_biophysics_from_excel
import typing
from rekuest_next.widgets import AssignWidgetInput, AssignWidgetKind


from typing import Callable, Awaitable, TypeVar, List
import asyncio


T = TypeVar("T")


async def track_with_progress(
    future_builder: Callable[[int], Awaitable[T]],
    iterations: int,
) -> List[T]:
    completed = 0

    async def wrapper(i: int) -> T:
        nonlocal completed
        result = await future_builder(i)
        completed += 1
        try:
            await aprogress(100 * completed / iterations)
        except Exception as e:
            pass
        return result

    tasks = [asyncio.create_task(wrapper(i)) for i in range(iterations)]
    return await asyncio.gather(*tasks)


# Owrite with cordless
CELL_TOPOLOGY = TopologyInput(
    sections=[
        SectionInput(
            category="soma",
            id="soma",
            nseg=25,
            diam=30,
            length=30,
            connections=[],
        ),
        SectionInput(
            category="dend",
            id="dendrite",
            nseg=10,
            diam=1.0,
            length=120,
            connections=[ConnectionInput(parent="soma", location=1.0)],
        ),
        SectionInput(
            category="dend",
            id="apicalDend1",
            nseg=10,
            diam=1.0,
            length=120,
            connections=[ConnectionInput(parent="soma", location=1.0)],
        ),
        SectionInput(
            category="dend",
            id="apicalDend2",
            nseg=10,
            diam=1.0,
            length=120,
            connections=[ConnectionInput(parent="soma", location=1.0)],
        ),
        SectionInput(
            category="dend",
            id="apicalDend3",
            nseg=10,
            diam=1.0,
            length=120,
            connections=[ConnectionInput(parent="soma", location=1.0)],
        ),
        SectionInput(
            category="dend",
            id="basalDend1",
            nseg=10,
            diam=1.0,
            length=120,
            connections=[ConnectionInput(parent="soma", location=1.0)],
        ),
        SectionInput(
            category="AIS_dist",
            id="ais_dist",
            nseg=40,
            diam=1.22,
            length=30,
            connections=[ConnectionInput(parent="soma", location=1.0)],
        ),
        SectionInput(
            category="axon",
            id="distalAxon",
            nseg=30,
            diam=1.0,
            length=300,
            connections=[ConnectionInput(parent="ais_dist", location=1.0)],
        ),
    ]
)

BIOPHYSICS = BiophysicsInput(
    compartments=[
        CompartmentInput(
            id="soma",
            mechanisms=["gpasyn", "gkdr", "gpas", "gkca", "gskv"],
            sectionParams=[
                SectionParamMapInput(
                    param="gpasyn",
                    mechanism="gpasyn",
                    description="synaptic conductance",
                    value=0.0,
                )
            ],
        )
    ]
)

CELL_BIO = load_biophysics_from_excel("biophysics_simple_fork_210330_v1.xlsx")


def build_neuron_model(
    ih_modifier: float, ais_len: float, synapse_count: int, title: str
) -> NeuronModel:
    topo = CELL_TOPOLOGY.model_copy(deep=True)
    topo.model_config["frozen"] = False
    topo.get_section_for_id("ais_dist").length = ais_len

    biophysics = CELL_BIO.model_copy(deep=True)

    biophysics.model_config["frozen"] = False

    biophysics.get_compartment_for_id("soma").get_section_param_for_id(
        "gbar_hNa"
    ).value = ih_modifier

    biophysics.get_compartment_for_id("AIS_dist").get_section_param_for_id(
        "gnabar_inaT"
    ).value = 5
    biophysics.get_compartment_for_id("AIS_dist").get_section_param_for_id(
        "gkbar_ikdT"
    ).value = 0.000001
    biophysics.get_compartment_for_id("AIS_dist").get_section_param_for_id(
        "gkbar_imZ"
    ).value = 0.00001

    for section in biophysics.compartments:
        if section.global_params:
            for param in section.global_params:
                if param.param == "e_pas":
                    pass
                    # Set the resting potential to -70 mV
                    param.value = -70.0

    print(
        biophysics.get_compartment_for_id("AIS_dist")
        .get_section_param_for_id("gnabar_inaT")
        .value
    )

    positions = np.linspace(0.45, 0.55, synapse_count)

    config = ModelConfigInput(
        cells=[
            CellInput(
                id="cell_1",
                biophysics=biophysics,
                topology=topo,
            )
        ],
        netSynapses=[
            NetSynapseInput(
                id=f"syn_{i}",
                cell="cell_1",
                location="ais_dist",
                position=positions[i],  # Offset position
                e=-70,  # -70 for shunting instead of -75 but -75 is more realistic
                tau1=5.0,
                tau2=50.0,
                kind=SynapseKind.EXP2SYN,
            )
            for i in range(synapse_count)
        ],
        netStimulators=[
            NetStimulatorInput(
                id=f"stim_{i}", start=i * 5.0, number=100000, interval=2.0
            )
            for i in range(synapse_count)
        ],
        netConnections=[
            NetConnectionInput(
                id=f"conn_{i}",
                kind=ConnectionKind.SYNAPSE,
                weight=0.00005,
                delay=1.0,
                netStimulator=f"stim_{i}",
                synapse=f"syn_{i}",
            )
            for i in range(synapse_count)
        ],
        vInit=-70,
        celsius=37,
    )

    model = create_neuronmodel(
        name=title,
        config=config,
    )
    return model


@register
async def simulate(model: NeuronModel) -> Simulation:
    return await arun_simulation(
        model=model,
        duration=200,
        records=[
            VRecord(
                cell="cell_1",
                location="soma",
                position=0.5,
            )
        ],
        stims=[
            CurrentClampStimulus(
                cell="cell_1",
                location="soma",
                position=0.5,
                amp=0.1,
                delay=20,
                duration=180,
            )
        ],
    )


@register
async def run_rmp(model: NeuronModel) -> Simulation:
    return await arun_simulation(
        model=model,
        duration=400,
        records=[
            VRecord(
                cell="cell_1",
                location="soma",
                position=0.5,
            )
        ],
        stims=[],
    )


async def caclulate_ih_sag_from_model(
    model: NeuronModel,
    rmp: float = -70.0,
    title: str = "ih_sag_experiment",
    percentage_of_change: float = 0.1,
) -> float:
    """
    Calculate the ih sag from the model.
    """

    process_pool = ProcessPoolExecutor(max_workers=8)

    simulations = await track_with_progress(
        lambda ix: asimulate(
            model=model,
            duration=400,
            records=[
                VRecord(
                    cell="cell_1",
                    location="ais_dist",
                    position=0.5,
                )
            ],
            stims=[
                CurrentClampStimulus(
                    cell="cell_1",
                    location="soma",
                    position=0.5,
                    amp=-0.1 * ix,
                    delay=100,
                    duration=200,
                )
            ],
            process_pool=process_pool,
        ),
        iterations=8,
    )

    print("Simulations completed.")

    sags = []
    injections = []
    stable_voltages = []
    max_voltages = []

    for index, simulation in enumerate(simulations):
        print("Processing simulation:", index)
        Imean = 0.1 * index

        time_trace = simulation.time_trace
        recording = simulation.recordings[0]

        v_trac = recording.trace.value

        # Create a figure for this simulation
        plt_fig = matplotlib.pyplot.figure(figsize=(10, 6))
        matplotlib.pyplot.plot(v_trac, label=f"Injection: {Imean}")
        matplotlib.pyplot.xlabel("Time (ms)")
        matplotlib.pyplot.ylabel("Voltage (mV)")
        matplotlib.pyplot.title(f"Voltage Trace - Injection: {Imean}")
        matplotlib.pyplot.legend()

        # Save the figure to disk
        output_dir = "voltage_traces"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(
            output_dir,
            f"{title}_{percentage_of_change}_ih_trace_injection_{Imean}.png",
        )
        plt_fig.savefig(output_path)
        matplotlib.pyplot.close(plt_fig)  # Close the figure to free memory
        print(f"Saved plot to {output_path}")

        print("Recording:", v_trac.shape)

        V_steady = float(
            recording.trace.value.sel(c=slice(8000, 11000)).mean().compute()
        )
        V_peak = float(recording.trace.value.sel(c=slice(2000, 6000)).min().compute())

        print(V_steady, V_peak)

        stable_voltages.append(V_steady)
        max_voltages.append(V_peak)

        sag = float(V_steady - V_peak)
        sags.append(sag)
        injections.append(Imean)
        print(f"Injection: {Imean}, Sag: {sag}")

    sags_ = np.array(sags)
    injs_ = np.array(injections)

    stable_voltages_ = np.array(stable_voltages) - rmp
    max_voltages_ = np.array(max_voltages) - rmp

    print("Stable Voltages:", stable_voltages_)
    print("Max Voltages:", max_voltages_)

    # Plot the ih sag vs current injection relationship
    slope = np.polyfit(max_voltages_, stable_voltages, 1)[0]
    print(f"Slope: {slope}")
    return slope  # Return the slope of the ih sag vs current injection relationship


async def calculate_rheobase_for_model(
    model: NeuronModel,
    title: str = "rheobase_experiment",
    percentage_of_change: float = 0.1,
):
    process_pool = ProcessPoolExecutor(max_workers=8)
    global_iterations = 0
    i = 1
    current_injection = 0.1  # Start with a small current injection
    step_size = 0.1  # Initial step size for current injection
    while True:
        simulation = await asimulate(
            model=model,
            duration=200,
            records=[
                VRecord(
                    cell="cell_1",
                    location="distalAxon",
                    position=0.5,
                )
            ],
            stims=[
                CurrentClampStimulus(
                    cell="cell_1",
                    location="soma",
                    position=0.5,
                    amp=current_injection,
                    delay=50,
                    duration=500,
                )
            ],
            process_pool=process_pool,
        )

        print("Simulation completed for current injection:", i)
        v_trac = simulation.recordings[0].trace.value
        t_trac = simulation.time_trace

        # Find if there are any action potentials (threshold crossing)
        threshold = 0  # Threshold for AP detection (0 mV is a common threshold)
        ap_detected = False

        # Create a figure for this simulation
        plt_fig = matplotlib.pyplot.figure(figsize=(10, 6))
        matplotlib.pyplot.plot(v_trac, label=f"Injection: {current_injection}")
        matplotlib.pyplot.xlabel("Index (time steps)")
        matplotlib.pyplot.ylabel("Voltage (mV)")
        matplotlib.pyplot.title(f"Voltage Trace - Injection: {current_injection}")
        matplotlib.pyplot.legend()

        # Save the figure to disk
        output_dir = "voltage_traces"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(
            output_dir,
            f"{title}_{percentage_of_change}_rheobase_trace_injection_{current_injection}.png",
        )
        plt_fig.savefig(output_path)
        matplotlib.pyplot.close(plt_fig)  # Close the figure to free memory

        # Check for threshold crossings that indicate an AP
        if np.any(v_trac > threshold):
            ap_detected = True
            print(
                f"Action potential detected at current injection: {current_injection} nA"
            )

            if global_iterations > 3:
                # get first ap
                first_ap_index = np.where(v_trac > threshold)[0][0]
                print(f"First AP index: {first_ap_index}")

                # select around the first AP
                trace = v_trac[first_ap_index - 100 : first_ap_index + 100]
                t_trace = t_trac[first_ap_index - 100 : first_ap_index + 100]

                # Derivative (assumes uniform sampling)
                dT = float(t_trace[1] - t_trace[0])
                dvdt = np.gradient(trace, dT)

                # Detect AP start: first time dv/dt > 20
                over_20 = dvdt > 20
                ap_start_index = int(np.argmax(over_20))

                ap_start_value = float(trace[ap_start_index])
                print(f"AP Start Index: {ap_start_index}, Value: {ap_start_value}")

                # Create a figure for this simulation
                plt_fig = matplotlib.pyplot.figure(figsize=(10, 6))
                matplotlib.pyplot.plot(trace, label=f"Injection: {current_injection}")
                matplotlib.pyplot.axvline(
                    x=ap_start_index, color="red", linestyle="--", label="AP Start"
                )
                matplotlib.pyplot.axhline(
                    y=ap_start_value, color="green", linestyle="--", label="Threshold"
                )
                matplotlib.pyplot.xlabel("Index (time steps)")
                matplotlib.pyplot.ylabel("Voltage (mV)")
                matplotlib.pyplot.title(
                    f"Voltage Trace - Injection: {current_injection}"
                )
                matplotlib.pyplot.legend()

                output_path = os.path.join(
                    output_dir, f"{title}_{percentage_of_change}_firstap.png"
                )
                plt_fig.savefig(output_path)
                matplotlib.pyplot.close(plt_fig)  # Close the figure to free memory

                # You could return the rheobase current here
                process_pool.shutdown()
                return current_injection, ap_start_value

            else:
                global_iterations += 1
                current_injection = (
                    current_injection - step_size
                )  # Decrease current injection so that we can find the rheobase again
                step_size = (
                    step_size / global_iterations
                )  # Decrease step size so that we can find the rheobase more precisely
                i = 0
                print(
                    f"Global iterations: {global_iterations} - Current injection: {current_injection} nA - Step size: {step_size} nA"
                )

        if not ap_detected:
            print(f"No action potential at current injection: {current_injection} nA")
            current_injection = current_injection + step_size
            i += 1

            # Optional: stop after certain number of attempts
            if i > 40:  # Limit to prevent infinite loop
                process_pool.shutdown()
                raise ValueError(
                    "No action potential detected after 20 attempts. Increase current range."
                )


def test_model(
    ih_modifier: float,
    ais_len: float,
    synapse_count: int,
    title: str,
    percentage_of_change: float = 0.1,
) -> Dict[str, float | str | int]:
    """
    Test the model with the given parameters.
    """
    model = build_neuron_model(
        ih_modifier=ih_modifier,
        ais_len=ais_len,
        synapse_count=synapse_count,
        title="Test Model",
    )

    rmp = unkoil(run_rmp, model)
    rmp = float(np.mean(rmp.recordings[0].trace.data[-800:].compute()))

    ih_sag_exp = unkoil(
        caclulate_ih_sag_from_model,
        model,
        rmp=rmp,
        title=title,
        percentage_of_change=percentage_of_change,
    )

    rhoebase, ap_threshold = unkoil(
        calculate_rheobase_for_model,
        model,
        title=title,
        percentage_of_change=percentage_of_change,
    )
    print(f"----{title}----")
    print(f"Ih Sag: {ih_sag_exp}")
    print(f"Axon RMP: {rmp}")
    print(f"Rheobase: {rhoebase}")

    return {
        "title": title,
        "ih_sag": ih_sag_exp,
        "rmp": rmp,
        "rheobase": rhoebase,
        "ap_threshold": ap_threshold,
        "percentage_of_change": percentage_of_change,
        "synapse_count": synapse_count,
        "ais_len": ais_len,
        "ih_modifier": ih_modifier,
    }


def find_ih_modifier():
    axo_ais_length = 31.8
    sham_ais_length = 28.6

    axo_synapse_count = 8
    sham_synapse_count = 14

    sham_ih_modifier = 0.001
    axo_ih_modifier = 0.1

    res = []

    steps = 10

    ihranges = np.linspace(
        sham_ih_modifier, axo_ih_modifier, 10
    )  # Sweep ih modifier from axo to sham
    for index, ih_modifier in enumerate(ihranges):
        res.append(
            test_model(
                ih_modifier=ih_modifier,
                ais_len=sham_ais_length,
                synapse_count=sham_synapse_count,
                title=f"ih_modifier",
                percentage_of_change=index / (steps - 1),
            )
        )

    aisranges = np.linspace(
        sham_ais_length, axo_ais_length, 10
    )  # Sweep ais length from axo to sham
    for index, ais_len in enumerate(aisranges):
        res.append(
            test_model(
                ih_modifier=sham_ih_modifier,
                ais_len=ais_len,
                synapse_count=sham_synapse_count,
                title=f"ais_length",
                percentage_of_change=index / (steps - 1),
            )
        )

    sranges = np.linspace(
        sham_synapse_count, axo_synapse_count, 10
    )  # Sweep synapse count from axo to sham
    for index, synapse_count in enumerate(sranges):
        res.append(
            test_model(
                ih_modifier=sham_ih_modifier,
                ais_len=sham_ais_length,
                synapse_count=int(synapse_count),
                title=f"synapse_count",
                percentage_of_change=index / (steps - 1),
            )
        )

    for index, v in enumerate(zip(aisranges, ihranges, sranges)):
        ais, ih_modifier, synapse = v
        res.append(
            test_model(
                ih_modifier=ih_modifier,
                ais_len=ais,
                synapse_count=int(synapse),
                title=f"all",
                percentage_of_change=index / (steps - 1),
            )
        )

    z = pd.DataFrame.from_records(res)
    print(z)

    z.to_csv("ih_modifier_results.csv")


if __name__ == "__main__":
    with easy("gggg") as e:
        from neuron import h

        # print neuron version
        print("Neuron version:" + h.nrnversion())

        find_ih_modifier()

        axo_ais_length = 31.8
        sham_ais_length = 28.6

        axo_synapse_count = 8
        sham_synapse_count = 14

        # find the correct ih_value modifier

        axo_ih_modifier = 0.4
        sham_ih_modifier = 0.1

        # findings
        axon_rmp = -70
        sham_rmp = -75

        axo_ih = 0.8
        sham_ih = 0.89

        sham_rheobase = 0.1
        axo_rheobase = 0.15
