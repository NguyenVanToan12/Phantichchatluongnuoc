import os
import subprocess
import sys

def run_script(script_name):
    print(f"\n{'='*50}")
    print(f"Running {script_name}...")
    print(f"{'='*50}\n")
    try:
        subprocess.run([sys.executable, script_name], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running {script_name}: {e}")
    except FileNotFoundError:
        print(f"Could not find Python executable or script {script_name}")

def main():
    scripts = [
        "01_association_rules.py",
        "02_clustering.py",
        "03_classification.py",
        "04_semi_supervised.py",
        "05_regression.py"
    ]
    
    print("Starting Water Quality Analysis Project...")
    
    # Check if data file exists
    if not os.path.exists("water_potability (1).csv"):
        print("Error: 'water_potability (1).csv' not found in current directory.")
        return

    for script in scripts:
        if os.path.exists(script):
            run_script(script)
        else:
            print(f"Warning: Script {script} not found, skipping.")
            
    print("\nProject execution finished. Check the generated plots and outputs.")

if __name__ == "__main__":
    main()
