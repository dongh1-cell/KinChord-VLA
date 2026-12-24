"""Matched six-task schedules. A single optimizer step consumes a complete task set."""
from . import build9a, build9b
from .dataset9a import Pilot9, schedule
from .eval9 import TASKS


class Six:
    def __init__(self,partition,*,visual_motion=True):
        self.partition = partition
        self.air = Pilot9(partition,side_push=True,visual_motion=visual_motion)
        self.contact = Pilot9(partition,build9b.ROOT,tasks=build9b.TASKS,side_task="insert",
                              visual_motion=visual_motion)
        self.rows = {**self.air.rows,**self.contact.rows}
        if len(self.rows)!=1200 or any(not r["accepted"] for r in self.rows.values()):
            raise ValueError("Expected 1200 accepted trajectories")

    def epoch(self,seed):
        return schedule(self.rows,self.partition,seed,TASKS)

    def example(self,key,t):
        return (self.contact if key in self.contact.rows else self.air).example(key,t)

    def held_out(self):
        return sorted(self.epoch(0))


def inputs():
    return [build9a.REFERENCE,build9a.ROOT/"side/index.json",build9b.ROOT/"side/index.json",
            *(root/name for root in (build9a.ROOT,build9b.ROOT)
              for name in ("protocol.json","manifest.json"))]
