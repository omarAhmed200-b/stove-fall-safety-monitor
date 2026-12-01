"""Run the integrated stove and fall monitor with a live camera.

By default the first camera is used. For another camera, use for example:
    python Python_Codes/camera.py --source 1
All integrated-monitor options, such as --imgsz and --stove-conf, are accepted.
"""

from integrated_monitor import main


if __name__ == "__main__":
    main()
