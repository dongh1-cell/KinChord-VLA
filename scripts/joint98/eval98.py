"""Execute the unchanged evaluator, checking for other jobs between scenes."""
import guard98,sys
from pathlib import Path

def run():
    guard98.acquire()
    from route_a import evaluate88
    original=evaluate88.trajectory_id
    def guarded(*args):
        guard98.check()
        return original(*args)
    evaluate88.trajectory_id=guarded
    root=Path(sys.argv[1])
    part=sys.argv[2]
    evaluate88.evaluate(root/'full',root/part,part,40,rollout_seed=8801)

if __name__=='__main__':
    try:run()
    except RuntimeError as e:
        if str(e).startswith('YIELD '):
            print(e,flush=True)
            sys.exit(75)
        raise
