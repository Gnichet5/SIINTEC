"""Sample CPU and optional GPU use without sharing the stop signal and results."""

import multiprocessing
import os
from statistics import mean

import psutil
import pynvml


def monitor_resources(stop, result, process_id):
    with result:
        process = psutil.Process(process_id)
        gpu_initialized = False
        gpu_handle = None
        try:
            pynvml.nvmlInit()
            gpu_initialized = True
            gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except pynvml.NVMLError:
            pass

        cpu_usage, gpu_usage = [], []
        try:
            process.cpu_percent()
            while not stop.wait(1):
                cpu_usage.append(process.cpu_percent())
                if gpu_handle is not None:
                    try:
                        gpu_usage.append(pynvml.nvmlDeviceGetUtilizationRates(gpu_handle).gpu)
                    except pynvml.NVMLError:
                        gpu_handle = None
        finally:
            if gpu_initialized:
                pynvml.nvmlShutdown()

        result.send({
            "cpu_mean": mean(cpu_usage) if cpu_usage else 0,
            "gpu_mean": mean(gpu_usage) if gpu_usage else 0,
        })


class ResourceMonitor:
    def __enter__(self):
        ctx = multiprocessing.get_context("spawn")
        self.stop = ctx.Event()
        self.receiver, sender = ctx.Pipe(duplex=False)
        self.process = ctx.Process(
            target=monitor_resources, args=(self.stop, sender, os.getpid())
        )
        try:
            self.process.start()
        except BaseException:
            self.receiver.close()
            self.process.close()
            raise
        finally:
            sender.close()
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.stop.set()
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=5)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join()
                raise RuntimeError("Resource monitor did not stop in time")
            if self.process.exitcode != 0:
                raise RuntimeError("Resource monitor failed to return measurements")
            try:
                self.result = self.receiver.recv()
            except (EOFError, BrokenPipeError) as error:
                raise RuntimeError("Resource monitor closed without measurements") from error
        except RuntimeError as error:
            if exc is None:
                raise
            exc.add_note(str(error))
        finally:
            self.receiver.close()
            self.process.close()
