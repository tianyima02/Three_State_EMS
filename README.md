# Introduction

This code is for the algorithm we developed in the paper "Approximating the Performance of Three-State Emergency Service Systems." It includes an interactive tool using real EMS data to aid the operational decisions of EMS managers.

The code analyzes a three-state emergency service system using an exact method, our approximation, and simulation. In the St. Paul demonstration, users can drag units onto a map and compare predicted response times and utilization. [Open the interactive map](https://tianyima02.github.io/Three_State_EMS/) or [watch the demonstration video](https://tianyima02.github.io/Three_State_EMS/interface.mp4).

<img src="assets/Saint_Paul.png" width="600"/>


# Installation Instructions

## Requirements

- Algorithm Codes: 
  - Python is required.
  - Both MacOS and Windows have been tested and are confirmed to work.
- Interactive Tool:
  - Webpage that can access Internet

## Codes

- Algorithm Codes:
  - Place `Three_States.py` and `block_prob.py` in the same folder.
  - In `Three_States.py`, a sample code for implementation is provided.
- Interactive Interface:
  1.  Go to webpage [https://tianyima02.github.io/Three_State_EMS/](https://tianyima02.github.io/Three_State_EMS/)
  2. It will show “Loading, please wait” for a while
  3. After it shows “Ready to start. Please click or touch page”, click anywhere to enter.
  4. It may take a while until you see a webpage that shows a map. Then, you can interact with the map!



## Publishing the interactive tool

GitHub Pages serves the prebuilt map and `interface.mp4` from `Map_Tool/build/web/`. The browser uses a compiled WebAssembly module for travel times and demand-weighted calculations. The map geography and station markers are part of the public demonstration.

To deploy at the existing address, select **Settings → Pages → Build and deployment → Source → GitHub Actions**. Pushing to `main` or `master` runs **Deploy St. Paul Map**. To publish an existing commit, open the workflow under **Actions** and select **Run workflow**. [GitHub Pages settings](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

To preview the prepared site locally, run this command from the repository root and open `http://localhost:8000/`. The browser loads the Pygbag runtime from its CDN on first use.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory Map_Tool/build/web
```

To rebuild from the offline source, keep the calibration in `model/calibration.py`, the travel-time implementation in `model/travel_time.c`, and the demand weights in `model/demand.json`. Run the following commands from the source directory using Python 3.11. Commit the regenerated files in `Map_Tool/build/web/` to publish them.

```sh
python -m pip install -r requirements-build.txt
python tools/build_pages.py
```

# Algorithm Codes

## Structure

- `block_prob.py`: Helper functions
- `Three_States.py`: Main classes and functions
  - `class Two_State_Hypercube()`: Hypercube model for two-state systems
  - `class Three_State_Hypercube()`: Hypercube model for three-state systems

## Sample Implementation

```python
# Initialize a three-state system with
# Type-1 call rate 8, average service rate 25
# Type-2 call rate 10, average service rate 20
system = Three_State_Hypercube({'Lambda_1': 8, 'Mu_1': 25, 'Lambda_2': 10, 'Mu_2': 20})

# Update the total number of units to N=7
# Assign N_1=2 units for Type-1
# Assign N_2=3 units for Type-2
# Set the number of atoms K=30
system.Update_Parameters(N=7, N_1=2, N_2=3, K=30)

# Create two subsystems
system.Creat_Two_Subsystems()

# Initialize two subsystems with heterogeneous service rates:
# Center service rates around 25 and 20
system.sub1.Random_Mu(25, radius=0.8)
system.sub2.Random_Mu(20, radius=0.8)

# Generate random preference lists
system.sub1.Random_Pref(seed=1)
system.sub2.Random_Pref(seed=1)

# Generate random time matrices
system.sub1.Random_Time_Mat(t_min=1, t_max=10, seed=1)
system.sub2.Random_Time_Mat(t_min=1, t_max=10, seed=1)

# Allocate arrival rates randomly among all atoms
system.sub1.Random_Fraction(seed=1)
system.sub2.Random_Fraction(seed=1)

# Solve the system using the exact method
system.Solve_3state_Hypercube()
print(system.rho_hyper_1, system.rho_hyper_2, system.Get_MRT_3state())

# Solve the system using our method
system.Reset_Alpha()
system.Linear_Alpha()
print(system.sub1.rho_approx, system.sub2.rho_approx, system.Get_MRT_Approx_3state())

# Solve the system using simulation
MRT_1, MRT_2, _, rho_sim_1, rho_sim_2, _ = system.Simulator_Mu_nj(type="vec")
print(rho_sim_1, rho_sim_2, MRT_1, MRT_2)
```



# Interactive Tool

## Icons

|Icon| Meaning                                | Action                                                       |
| -- | --------------------------------------------- | ------------------------------------------------------------ |
|<img src="./assets/joint.png" alt="joint" width="40" />| Joint unit                                    | Drag from the sidebar to add a station.<br>Drag units on the map to change their location.<br>Right-click to delete from the map |
|<img src="./assets/fire.png" alt="fire" width="40" />| Fire unit                                     | Drag from the sidebar to add a unit.<br>Drag units on the map to change their location.<br>Right-click to delete a unit from the map. |
|<img src="./assets/med.png" alt="med" width="40" />| Medical unit                                  | Drag from the sidebar to add a unit.<br>Drag units on the map to change their location.<br>Right-click to delete a unit from the map. |
|<img src="./assets/start.png" alt="start" width="40" />| Begin evaluation                              | Left-click to run.                                           |
|<img src="./assets/stpaul.jpg" alt="stpaul" width="40" />| Allocate units<br>based on real configuration | Left-click to show the configuration.                        |
|<img src="./assets/switch.png" alt="switch" width="40" />| Switch between<br>fire and EMS assessment     | Left-click to switch.                                        |
|<img src="./assets/uti.png" alt="uti" width="40" />| Show or hide<br>unit utilization              | Left-click to switch.                                        |
|<img src="./assets/clear-icon.png" alt="clear-icon" width="40" />| Clear all units on the map                    | Left-click to clear.                                         |

## Implementations

### Configure allocations

- Drag existing units on the map to their locations.
- Drag from the right sidebar to add units:
  - Black circle: a joint unit.
  - Red square: an EMS unit.
  - Blue square: a fire unit.
- Right-click on units on the map to delete a unit.
- Clear all units.

### Assess system

- The utilization of every unit in both calls is shown around the icon.
- Mean response time for each district is displayed on the map:
  - The values, plotted in black in the middle of each district, show the Mean Response Time (MRT).
  - Districts are color-coded, with green denoting shorter response times and red denoting longer response times.
  - Total response times for both the fire and EMS systems are displayed at the bottom.
- Values are immediately updated after each configuration change.



# Reference

- Approximating the Performance of Three-State Emergency Service Systems. 

## Contact

- Cheng Hua: cheng.hua@sjtu.edu.cn
- Tianyi Ma: tm693@cornell.edu

