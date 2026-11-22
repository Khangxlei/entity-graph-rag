import subprocess
import sys


def run_target_script(script_path: str, args_list: list, stream_output: bool = True):
    """
    Runs a target Python script with specified command-line arguments.

    :param script_path: Path to the target .py script.
    :param args_list: List of arguments (e.g., ["--model_name", "llama3", "--top_k", "5"]).
    :param stream_output: If True, prints stdout in real time. If False, captures and returns it.
    """
    # Use sys.executable to ensure it runs with the same Python environment
    command = [sys.executable, script_path] + args_list

    print(f"Executing: {' '.join(command)}\n" + "=" * 50)

    if stream_output:
        # Stream output in real-time (best for long training/inference tasks)
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        for line in process.stdout:
            print(line, end="")

        process.wait()
        if process.returncode != 0:
            print(f"\n[Error] Script failed with return code {process.returncode}")

    else:
        # Capture all output at once
        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if result.returncode == 0:
            print("--- Output ---")
            print(result.stdout)
        else:
            print("--- Error ---")
            print(result.stderr)


if __name__ == "__main__":
    target_script = "evaluate_gnn.py"

    for model in ['llama3', 'qwen3', 'llama70', 'gpt4o']:
        for dataset in ['realtime_qa', 'RGB', 'mh-rag']:
            for attack in ['PR', 'CR', 'PIA', 'CLEAN']:
                for adv_per_query in [5]: # only used for PoisonedRAG
                    arguments_to_pass = [
                        "--model_name", model,
                        "--attack_method", attack,
                        "--dataset", dataset,
                        "--adv_per_query", str(adv_per_query),
                    ]

                    run_target_script(target_script, arguments_to_pass, stream_output=True)

