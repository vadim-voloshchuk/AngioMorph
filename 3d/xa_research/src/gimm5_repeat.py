"""Second initialization only, holding phantom seeds, schedule and inputs fixed."""
from pathlib import Path
import argparse

INIT=701153


def direct(g):
    build=g.build
    g.OUT=g.OUT/'repeat'
    def alternate():
        old=g.SEED
        try:
            g.SEED=INIT
            return build()
        finally:
            g.SEED=old
    g.build=alternate


def main(stage):
    if stage=='score':
        import gimm5_score as score
        score.OUT=score.OUT/'repeat'
        return score.main()
    import gimm5 as g
    direct(g)
    if stage=='train':
        g.train(640)
        path=g.OUT/'training.json'
        train=g.read(path)
        train.update(weight_seed=INIT,repeat_source=g.sha(Path(__file__)))
        g.write(path,train)
    elif stage=='predict':
        import gimm5_predict as m
        import gimm5_chunk as chunk
        chunk.configure(m)
        assert m.OUT==g.OUT
        m.main()
        path=g.OUT/'freeze.json'
        result=g.read(path)
        result.update(weight_seed=INIT,repeat_source=g.sha(Path(__file__)),
                      chunks_source=g.sha(Path(chunk.__file__)))
        first=g.read(g.OUT.parent/'freeze.json')
        for key,data in result['files'].items():
            assert data['input_sha']==first['files'][key]['input_sha']
        g.write(path,result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['train','predict','score'])
    main(parser.parse_args().stage)
