# The Corpus hex globe: count the cells (uv, the corpus package), render with Blender, encode with ffmpeg.
# CACHE holds the Corpus data/ download (about 9 GB). Set RESOLUTION=3 and GAP=0.12 for the coarse variant.
CACHE ?= $(HOME)/.cache/georeset-globe
REVISION ?= main
RESOLUTION ?= 5
GAP ?= 0
BLENDER ?= blender
FRAMES ?= 240
FPS ?= 24
LOOP_SIZE ?= 720 720
LOOP_SAMPLES ?= 24
OUT ?= out
TAG := res$(RESOLUTION)

.PHONY: all cells still loop

all: still loop  ## The still and the turntable loop of RESOLUTION

cells: $(OUT)/cells-$(TAG).npz  ## Sentences per cell, from the Hub

$(OUT)/cells-$(TAG).npz:
	mkdir -p $(OUT)
	uv run --project ../../packages/corpus python cells.py --cache $(CACHE) --revision $(REVISION) \
	  --resolution $(RESOLUTION) --out $@

still: $(OUT)/cells-$(TAG).npz  ## globe-RESOLUTION.png, 2000 px square
	$(BLENDER) -b -P globe.py -- --cells $< --still $(abspath $(OUT))/globe-$(TAG).png --gap $(GAP)

loop: $(OUT)/cells-$(TAG).npz  ## globe-RESOLUTION.mp4 and .webm: one turn, seamless when looped
	mkdir -p $(OUT)/frames-$(TAG)
	$(BLENDER) -b -P globe.py -- --cells $< --loop $(abspath $(OUT))/frames-$(TAG) --frames $(FRAMES) \
	  --size $(LOOP_SIZE) --samples $(LOOP_SAMPLES) --gap $(GAP)
	ffmpeg -y -loglevel error -framerate $(FPS) -i $(OUT)/frames-$(TAG)/%04d.png -c:v libx264 -preset slow \
	  -crf 26 -pix_fmt yuv420p -movflags +faststart $(OUT)/globe-$(TAG).mp4
	ffmpeg -y -loglevel error -framerate $(FPS) -i $(OUT)/frames-$(TAG)/%04d.png -c:v libvpx-vp9 -b:v 0 \
	  -crf 38 -row-mt 1 -pix_fmt yuv420p $(OUT)/globe-$(TAG).webm
