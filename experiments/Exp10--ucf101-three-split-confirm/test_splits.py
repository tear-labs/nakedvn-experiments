from pathlib import Path
import experiment


def parse_split(root: Path, split: int):
    train = {line.split()[0] for line in (root / f"trainlist0{split}.txt").read_text().splitlines() if line.strip()}
    test = {line.strip() for line in (root / f"testlist0{split}.txt").read_text().splitlines() if line.strip()}
    return train, test


def test_official_split_parser_on_fixture(tmp_path):
    for split in (1, 2, 3):
        (tmp_path / f"trainlist0{split}.txt").write_text("A/v_g01_c01.avi 1\n")
        (tmp_path / f"testlist0{split}.txt").write_text("B/v_g02_c01.avi\n")
        train, test = parse_split(tmp_path, split)
        assert not train & test
        assert train | test == {"A/v_g01_c01.avi", "B/v_g02_c01.avi"}

def test_membership_and_group_holdout(tmp_path):
    records = [{"path":"A/a_g01_c01.avi","label":0,"group":1},{"path":"A/a_g01_c02.avi","label":0,"group":1},{"path":"A/a_g02_c01.avi","label":0,"group":2},{"path":"B/b_g03_c01.avi","label":1,"group":3}]
    (tmp_path/"trainlist02.txt").write_text("A/a_g01_c01.avi 1\nA/a_g01_c02.avi 1\nA/a_g02_c01.avi 1\n")
    (tmp_path/"testlist02.txt").write_text("B/b_g03_c01.avi\n")
    train_names,test_names=experiment.official_membership(tmp_path,2,{r["path"] for r in records},4)
    train,val,test=experiment.partition_records(records,train_names,test_names)
    assert set(train).isdisjoint(val) and test == [3]
    assert not ({(records[i]["label"],records[i]["group"]) for i in train} & {(records[i]["label"],records[i]["group"]) for i in val})
