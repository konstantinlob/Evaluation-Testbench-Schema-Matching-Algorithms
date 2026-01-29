import os, sys; sys.path.append(os.path.dirname(__file__))
import runner
import time
import psutil
import threading
import config_parser
import argparse as ap

def monitor_resources(stop_flag):
    while not stop_flag.is_set():
        process = psutil.Process(os.getpid())
        cpu_percent = process.cpu_percent(interval=0.5) / psutil.cpu_count(logical=True)
        ram_usage_per = process.memory_percent()
        ram_usage_mb = process.memory_info().rss / (1024 * 1024)

        print(f"[Resource Monitor] Process CPU Usage: {cpu_percent:.1f}% | Process RAM Usage: {ram_usage_per:.1f}% | RAM Usage: {ram_usage_mb:.2f} MB".ljust(100), end='\n')
        time.sleep(0.5)

stop_flag = threading.Event()
monitor_thread = threading.Thread(target=monitor_resources, args=(stop_flag,))
monitor_thread.start()

start_time = time.time()

parser = ap.ArgumentParser()

parser.add_argument('config', nargs=ap.ONE_OR_MORE)

args = parser.parse_args()

for config_file in args.config:
    parsed = config_parser.parse(config_file)
    runner.run_config(parsed)
    # runner.run_eval(parsed)

stop_flag.set()
monitor_thread.join()
end_time = time.time()
print(f"\nExecution Time: {end_time - start_time:.2f} seconds")

