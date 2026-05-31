import sys
import numpy as np
from matplotlib import pyplot as plt

# Drake imports for building a MultibodyPlant, parser, simulator, and Meshcat visualization.
from pydrake.all import (
    AddMultibodyPlantSceneGraph,
    DiagramBuilder,
    FindResourceOrThrow,
    LogVectorOutput,
    Meshcat,
    MeshcatVisualizer,
    MeshcatVisualizerParams,
    Parser,
    Simulator,
)
from pydrake.examples import AcrobotSpongController


def run_acrobot_visual_simulation(duration=10.0, initial_state=None):
    """Run an Acrobot simulation and visualize it in Meshcat.

    Args:
        duration: Total simulation time in seconds.
        initial_state: A 4-element array [theta1, theta2, omega1, omega2].
    """

    # Default initial state if none is provided.
    # [theta1, theta2, omega1, omega2]
    if initial_state is None:
        initial_state = np.array([0.1, 0.2, 0.2, 0.5])

    # Create a Diagram builder and attach a plant with a SceneGraph for visualization.
    builder = DiagramBuilder()
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.0)

    # Load the standard Acrobot URDF model into the plant.
    parser = Parser(plant)
    acrobot_urdf = FindResourceOrThrow("drake/examples/acrobot/Acrobot.urdf")
    parser.AddModels(acrobot_urdf)
    plant.Finalize()

    # Add the standard Acrobot controller and wire it to the plant.
    controller = builder.AddSystem(AcrobotSpongController())
    builder.Connect(plant.get_state_output_port(), controller.get_input_port(0))
    builder.Connect(controller.get_output_port(0), plant.get_actuation_input_port())

    # Set up Meshcat visualization and attach it to the diagram.
    meshcat = Meshcat()
    meshcat_viz_params = MeshcatVisualizerParams(publish_period=0.01)
    MeshcatVisualizer.AddToBuilder(
        builder,
        scene_graph.get_query_output_port(),
        meshcat,
        meshcat_viz_params,
    )

    # Add a logger that records plant state output during simulation.
    logger = LogVectorOutput(plant.get_state_output_port(), builder)
    logger.set_name("state_logger")

    # Build the complete diagram and create a simulator.
    diagram = builder.Build()
    simulator = Simulator(diagram)
    context = simulator.get_mutable_context()

    # Set the initial continuous state of the Acrobot plant.
    plant_context = diagram.GetMutableSubsystemContext(plant, context)
    plant_context.get_mutable_continuous_state().get_mutable_vector().SetFromVector(
        initial_state)

    # Print the Meshcat URL so the visualization can be opened in a browser.
    print(f"Meshcat URL: {meshcat.web_url()}")

    # Run the simulation in real time.
    simulator.set_target_realtime_rate(1.0)
    simulator.AdvanceTo(duration)

    # Plot the state data after simulation.
    log = logger.FindLog(context)
    plot_acrobot_results(log.sample_times(), log.data())


def plot_acrobot_results(t, state_data):
    """Plot joint angles, velocities, and phase portraits for the Acrobot."""

    # Indices for the Acrobot state vector: [theta1, theta2, omega1, omega2]
    theta1_idx = 0
    theta2_idx = 1
    theta1dot_idx = 2
    theta2dot_idx = 3

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # Plot joint angles over time.
    axes[0, 0].plot(t, state_data[theta1_idx, :], label='θ₁ (shoulder)')
    axes[0, 0].plot(t, state_data[theta2_idx, :], label='θ₂ (elbow)')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Angle (rad)')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    axes[0, 0].set_title('Joint Angles')

    # Plot joint velocities over time.
    axes[0, 1].plot(t, state_data[theta1dot_idx, :], label='θ₁̇ (shoulder)')
    axes[0, 1].plot(t, state_data[theta2dot_idx, :], label='θ₂̇ (elbow)')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Velocity (rad/s)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    axes[0, 1].set_title('Joint Velocities')

    # Plot the phase portrait of the first link.
    axes[1, 0].plot(state_data[theta1_idx, :], state_data[theta1dot_idx, :])
    axes[1, 0].set_xlabel('θ₁ (rad)')
    axes[1, 0].set_ylabel('θ₁̇ (rad/s)')
    axes[1, 0].grid(True)
    axes[1, 0].set_title('Phase Portrait: Shoulder')

    # Plot the phase portrait of the second link.
    axes[1, 1].plot(state_data[theta2_idx, :], state_data[theta2dot_idx, :])
    axes[1, 1].set_xlabel('θ₂ (rad)')
    axes[1, 1].set_ylabel('θ₂̇ (rad/s)')
    axes[1, 1].grid(True)
    axes[1, 1].set_title('Phase Portrait: Elbow')

    plt.tight_layout()
    plt.show()

    # Print the final state values after simulation.
    print("\nFinal State:")
    print(f"  θ₁ = {state_data[theta1_idx, -1]:.3f} rad")
    print(f"  θ₂ = {state_data[theta2_idx, -1]:.3f} rad")
    print(f"  θ₁̇ = {state_data[theta1dot_idx, -1]:.3f} rad/s")
    print(f"  θ₂̇ = {state_data[theta2dot_idx, -1]:.3f} rad/s")


if __name__ == "__main__":
    print(f"Running with interpreter: {sys.executable}")
    run_acrobot_visual_simulation(duration=10.0)
