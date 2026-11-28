# EMEN 7030 workstation commands

Copy each grey box as a whole and paste it into the terminal (right-click → Paste,
or Ctrl+Shift+V). Press Enter after each box.

## 1. Every time you open a new terminal

```bash
source ~/.emen7030_ws/miniconda3/bin/activate env_q1
```

```bash
cd ~/.emen7030_ws/master_project_q1_robot_soccer
```

The line should now start with `(env_q1)`.

## 2. Check progress (send a photo of the output)

```bash
bash scripts/emen7030/check.sh
```

## 3. Get the latest scripts (only when asked)

```bash
git pull
```

## 4. Restart training after a reboot or power cut (only when asked)

```bash
bash scripts/emen7030/start_phase2.sh
```

It skips finished runs and resumes interrupted ones. If it says training is
already running, nothing needs restarting.

## Leaving the workstation

Close the terminal, then lock the screen (Super+L). Do not log out or shut down.
