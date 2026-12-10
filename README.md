# 🤖 pib 4 Education · Robot Control

Python drivers for the [pib 4 Education](https://pib.rocks/education/) humanoid robot, with a simulator for trying out robot behavior before connecting hardware.

**Where to find the code:** `main` contains this project overview. The drivers, simulator, and developer documentation are on the `dev` branch.

## 🎯 Why this project exists

The project started with repairing a pib 4 Education and checking its basic functions on the robot. The goal is to make it possible to write interactions in Python that combine speech, gestures, sound, and visual feedback. For example, an application could listen for a button press, acknowledge it on the display, and speak a response without needing to know which USB device, ROS service, or audio backend handles each step.

## 📋 Project status

| Area | Where things stand on `dev` |
| --- | --- |
| **Physical robot** | Repairs and initial functional checks have been carried out. Python adapters are available for the seven devices below. Device behavior and limits still need to be verified on each physical setup. |
| **Development without hardware** | `SimulatedRobot` brings simulated devices together in one Python object. The test suite exercises interactions, invalid commands, relay timeouts, and concurrent operations. |
| **Application interface** | On the physical robot, applications still import individual drivers. A shared control service, robot-wide motion authorization, and HTTP routes are planned, not implemented yet. |

## 🚀 Quick start · No robot needed

From the repository root, use Python 3.12 or newer to run the simulation tests. No ROS, Docker, or hardware drivers are needed.

```sh
git switch dev
python src/test_simulated.py
```

**What you’ll see:** `[SIM]` messages in the terminal and `OK` when the suite passes. The scenarios check that a button press captures one photo, an invalid joint target leaves the entire pose unchanged, and an expired relay timer blocks the next move. No physical devices are activated.

### Try an interaction yourself

Start `python` from the `src` directory and paste this example. The simulated button changes the LED and triggers a greeting. Pressing it again while it is held does not fire a second event.

```python
from control.hardware.simulated import SimulatedRobot

robot = SimulatedRobot()

def greet(pressed):
    if pressed:
        robot.button.set_color(0, 120, 255)
        robot.speaker.say("Hello from pib!")
    else:
        robot.button.turn_off()

robot.button.on_state_changed(greet)
robot.button.press()    # Prints: [SIM] Speaker: Hello from pib!
robot.button.release()
```

The simulated speaker prints text rather than producing sound. Simulated cameras and microphones can use fixture bytes, which lets you check what an application does with a frame or recording without capturing anyone.

## ⚙️ Hardware at a glance

| Device | Physical adapter capabilities |
| --- | --- |
| Servos | Send single- or multi-joint targets through ROS 2; read position and current feedback. |
| Motor power relay | Switch the motor supply through a Tinkerforge relay Bricklet with a hardware timer. |
| RGB button | Read presses and releases and set the LED color through Tinkerforge. |
| Camera | Capture JPEG snapshots and record H.264 video from the OAK-D Lite USB camera. |
| Microphone | Record audio from the ReSpeaker array and transcribe speech with local Vosk models. |
| Speaker | Play WAV files and synthesize speech with eSpeak NG or Piper. |
| Display | Show images, play video, and handle touch input. |

On `dev`, `docs/pib-hardware.md` lists methods and prerequisites for each device. `docs/simulation-commands.md` covers the subset available through `SimulatedRobot`, which uses test data and console output instead of live images and sound.

### Moving from simulation to a physical device

- **Servos:** The servo adapter needs the robot's ROS 2 environment, generated `datatypes`, and a reachable motor backend. One controller serves the individual joints; reading position feedback and submitting a target are separate operations.
- **Button and motor relay:** These use Tinkerforge, not ROS 2. Supply the correct Bricklet UIDs and a connected `IPConnection`. The real button callback runs on a driver thread. If a button press should change the screen, queue the event and handle it on the display thread.
- **Camera, audio, and screen:** The physical adapters need access to their respective devices. The OAK-D Lite cannot be held by two processes at once; offline speech recognition needs local Vosk models. Passing the simulator tests does not verify USB access, audio routing, or the physical display.

For development setup, including the upstream backend submodule and Python dependencies, see `CONTRIBUTING.md` on `dev`. The simulator quick start does not require that setup.

## 🏗️ Planned architecture

**Today:** Python application → individual hardware adapters  
**Goal:** Python application or web client → central control service → device adapters

The service is intended to own the devices, coordinate actions, and check motion authorization before dispatching a pose. For example, if motor power expires halfway through a gesture, the controller should discard the remaining poses rather than restoring power and continuing.

The controller, service entry point, and HTTP routes are placeholders. Running the entry point does not start a service or expose terminal commands. A web interface and optional external AI services remain possible extensions, not prerequisites for using the drivers.

## 🛡️ Before moving the robot

> [!WARNING]
> Configure **measured joint limits** on the actual robot and supervise hardware tests. Neither software limits nor the relay timer replace a hardware emergency stop.

- **Motion:** An accepted command does not mean the joint reached its target.
- **Power:** The relay reports its output state, not measured motor voltage. Its timer can switch the output off independently of the Python process; it cannot confirm that a moving arm has come to rest.
- **Network access:** Access control and a central software stop are goals for the planned service. Do not rely on them as protections in the current driver-only setup.

## 🔒 Audio and image privacy

Keep captured audio and images local unless the people involved have explicitly agreed to external processing. Camera snapshots can stay in memory, and the microphone adapter supports local speech recognition. If an application adds a remote AI provider, that application must decide when data may leave the robot; there is no central consent mechanism today.

