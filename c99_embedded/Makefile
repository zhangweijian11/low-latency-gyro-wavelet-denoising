CC ?= gcc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -Iinclude
LDFLAGS ?= -lm

ifeq ($(OS),Windows_NT)
  EXE_EXT := .exe
  SHLIB := gyro_wavelet_nbg.dll
  SHLIB_FLAGS := -shared
else
  EXE_EXT :=
  SHLIB := libgyro_wavelet_nbg.so
  SHLIB_FLAGS := -shared -fPIC
endif

DEMO := demo_replay$(EXE_EXT)

.PHONY: all demo shared test clean

all: $(DEMO) $(SHLIB)

$(DEMO): src/gyro_wavelet_nbg.c demo_replay.c include/gyro_wavelet_nbg.h
	$(CC) $(CFLAGS) src/gyro_wavelet_nbg.c demo_replay.c -o $(DEMO) $(LDFLAGS)

$(SHLIB): src/gyro_wavelet_nbg.c host_bridge.c include/gyro_wavelet_nbg.h
	$(CC) $(CFLAGS) $(SHLIB_FLAGS) src/gyro_wavelet_nbg.c host_bridge.c -o $(SHLIB) $(LDFLAGS)

demo: $(DEMO)

shared: $(SHLIB)

test: $(DEMO)
	./$(DEMO)

clean:
	rm -f $(DEMO) $(SHLIB) demo_replay demo_replay.exe gyro_wavelet_nbg.dll libgyro_wavelet_nbg.so
