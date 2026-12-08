from georeset_photos import packs


def test_parse_reads_single_files_and_packs_and_refuses_the_rest():
    assert packs.parse("shard-00007.parquet") == packs.Covered("shard", 7, 7, packed=False)
    assert packs.parse("parts-00003-00009.parquet") == packs.Covered("part", 3, 9, packed=True)
    for bad in ["subset-00001.parquet", "shards-00001.parquet", "shard-00001-00002.parquet", "x.parquet"]:
        assert packs.parse(bad) is None


def test_names_of_a_pack_are_the_single_files_of_its_range():
    covered = packs.parse("shards-00003-00005.parquet")
    assert covered is not None
    assert covered.names() == [
        "shard-00003.parquet",
        "shard-00004.parquet",
        "shard-00005.parquet",
    ]


def test_is_single_tells_a_one_shard_file_from_a_pack():
    assert packs.is_single("captions/m/flickr/shard-00001.parquet")
    assert not packs.is_single("captions/m/flickr/shards-00001-00004.parquet")
    assert not packs.is_single("shape360/flickr/subset-00000.parquet")


def test_done_names_and_expand_open_the_packs():
    paths = ["e/flickr/shard-00009.parquet", "e/flickr/shards-00001-00002.parquet", "e/flickr/notes.parquet"]
    assert packs.done_names(paths) == {"shard-00009.parquet", "shard-00001.parquet", "shard-00002.parquet"}
    assert packs.expand([*paths, "top.parquet"]) == {
        "e/flickr/shard-00009.parquet",
        "e/flickr/shard-00001.parquet",
        "e/flickr/shard-00002.parquet",
        "e/flickr/notes.parquet",
        "top.parquet",
    }
