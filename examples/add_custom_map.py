"""Turn one coloured .obj mesh into a custom map that every example can use.

    uv run python examples/add_custom_map.py ~/scans/mesh.obj --name pump_track
    uv run python examples/run_pure_pursuit.py --track pump_track

Same as the `roboracer-add-map` command; see `--help` for up-axis, units, and route options.
"""

from roboracer_sim.tracks.obj_import import main

if __name__ == "__main__":
    main()
