import mujoco
import mujoco.viewer
import time
import os
import argparse

# Define the path to the XML files
# Assuming this script is run from the project root
MODEL_XML_PATH = os.path.join(os.path.dirname(__file__), "xml/scene.xml")
TEST_XML_PATH = os.path.join(os.path.dirname(__file__), "xml/scene_test.xml")

def main():
    parser = argparse.ArgumentParser(description="B2 Robot Visualizer")
    parser.add_argument(
        "--floating", "-f",
        action="store_true",
        help="Initialize robot in floating space (no ground, no gravity) for free motor position testing"
    )
    args = parser.parse_args()
    
    # Select model based on flag
    if args.floating:
        model_path = TEST_XML_PATH
        print("Running in FLOATING mode - no gravity, no ground, minimal inertia")
    else:
        model_path = MODEL_XML_PATH
        print("Running in NORMAL mode - with ground and physics")
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return

    print(f"Loading model from: {model_path}")
    
    try:
        # Load the model and data
        model = mujoco.MjModel.from_xml_path(model_path)
        data = mujoco.MjData(model)
    except ValueError as e:
        print(f"Error loading model: {e}")
        return

    print("Model loaded successfully. Launching viewer...")
    print("\nAvailable joints for position testing:")
    for i in range(model.njnt):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if joint_name and "floating" not in joint_name:
            print(f"  - {joint_name}")

    # Launch the passive viewer
    # We use launch_passive to allow for custom control logic if needed later,
    # though here we just step the simulation.
    with mujoco.viewer.launch_passive(model, data) as viewer:
        
        # Reset the simulation to the initial keyframe if widely available
        # model.key_qpos contains keyframes. 0 usually is a good default.
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        
        start_time = time.time()
        
        while viewer.is_running():
            step_start = time.time()

            # Step the physics
            mujoco.mj_step(model, data)

            # Sync the viewer with the latest data
            viewer.sync()

            # Time keeping to run at (roughly) real-time
            # model.opt.timestep is usually 0.002s
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

if __name__ == "__main__":
    main()
