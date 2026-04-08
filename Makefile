# Makefile for TTS-App CUDA C
#
# Build modes:
#   make          -- auto-detect (try nvcc, fall back to gcc)
#   make cuda     -- force CUDA build with nvcc
#   make cpu      -- force CPU-only build with gcc/clang
#   make clean    -- remove build artifacts
#   make run      -- build and run on port 5017

APP      = tts-server
SRC_CU   = main.cu
SRC_C    = mongoose.c
AUDIO_DIR = static/audio

# Detect nvcc
NVCC := $(shell command -v nvcc 2>/dev/null)

# Default: auto-detect
.PHONY: all cuda cpu clean run

all:
ifdef NVCC
	@echo ">>> nvcc found, building with CUDA support"
	$(MAKE) cuda
else
	@echo ">>> nvcc not found, building CPU-only (CUDA stubs)"
	$(MAKE) cpu
endif

# CUDA build (nvcc)
cuda: $(APP)_cuda
$(APP)_cuda: $(SRC_CU) $(SRC_C) mongoose.h
	nvcc -DUSE_CUDA -DMG_ENABLE_LOG=0 \
		-Xcompiler -Wall \
		-o $(APP) $(SRC_CU) $(SRC_C) \
		-lcurl -lm
	@echo ">>> Built $(APP) with CUDA support"

# CPU-only build (gcc/clang fallback)
cpu: $(APP)_cpu
$(APP)_cpu: $(SRC_CU) $(SRC_C) mongoose.h
	cc -Wall -Wno-unused-function -DMG_ENABLE_LOG=0 \
		-x c -o $(APP) $(SRC_CU) $(SRC_C) \
		-lm
	@echo ">>> Built $(APP) in CPU-stub mode (no GPU)"

clean:
	rm -f $(APP)
	rm -f $(AUDIO_DIR)/*.wav $(AUDIO_DIR)/*.mp3 $(AUDIO_DIR)/*.mp4
	rm -f $(AUDIO_DIR)/*.b64 $(AUDIO_DIR)/*.txt $(AUDIO_DIR)/*.json $(AUDIO_DIR)/*.png

run: all
	@mkdir -p $(AUDIO_DIR)
	./$(APP)
