import multiprocessing
import os
import time
import unittest
from contextlib import ExitStack, closing
from unittest.mock import patch

from utils import resource_monitor


def cpu_only(stop, sender, process_id):
    with patch.object(resource_monitor.pynvml, "nvmlInit",
                      side_effect=resource_monitor.pynvml.NVMLError(1)):
        resource_monitor.monitor_resources(stop, sender, process_id)


def fail_monitor(stop, sender, process_id):
    with sender:
        return


def crash_monitor(stop, sender, process_id):
    with sender:
        raise RuntimeError("simulated monitor failure")


class ResourceMonitorTest(unittest.TestCase):
    def test_monitor_process_failure(self):
        with patch.object(resource_monitor, "monitor_resources", crash_monitor):
            with self.assertRaisesRegex(RuntimeError, "failed to return"):
                with resource_monitor.ResourceMonitor():
                    pass

    def setUp(self):
        self.children = {p.pid for p in multiprocessing.active_children()}

    def tearDown(self):
        self.assertEqual(self.children, {p.pid for p in multiprocessing.active_children()})

    def test_immediate_stop(self):
        with patch.object(resource_monitor, "monitor_resources", cpu_only_target):
            with resource_monitor.ResourceMonitor() as monitor:
                self.assertIsNotNone(monitor.process.pid)
        self.assertEqual(monitor.result, {"cpu_mean": 0, "gpu_mean": 0})

    def test_stop_during_collection(self):
        ctx = multiprocessing.get_context("spawn")
        stop = ctx.Event()
        receiver, sender = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=cpu_only, args=(stop, sender, os.getpid()))
        proc.start()
        sender.close()
        try:
            time.sleep(1.4)
            self.assertTrue(proc.is_alive())
            stop.set()
            self.assertTrue(receiver.poll(5))
            result = receiver.recv()
            self.assertEqual(set(result), {"cpu_mean", "gpu_mean"})
            self.assertGreaterEqual(result["cpu_mean"], 0)
            self.assertEqual(result["gpu_mean"], 0)
            proc.join(5)
            self.assertEqual(proc.exitcode, 0)
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
            proc.close()
            receiver.close()

    def test_monitor_error(self):
        with patch.object(resource_monitor, "monitor_resources", fail_monitor):
            with self.assertRaisesRegex(RuntimeError, "without measurements"):
                with resource_monitor.ResourceMonitor():
                    pass

    def test_training_error_preserved_and_environment_closed(self):
        closed = []

        class Environment:
            def close(self):
                closed.append(True)

        with patch.object(resource_monitor, "monitor_resources", fail_monitor):
            with self.assertRaisesRegex(ValueError, "training failed") as caught:
                with resource_monitor.ResourceMonitor(), ExitStack() as environments:
                    environments.enter_context(closing(Environment()))
                    raise ValueError("training failed")
        self.assertEqual(closed, [True])
        self.assertIn("without measurements", caught.exception.__notes__[0])


def cpu_only_target(stop, sender, process_id):
    cpu_only(stop, sender, process_id)
