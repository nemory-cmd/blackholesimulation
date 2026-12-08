CC      ?= cc
CFLAGS  ?= -O3 -ffast-math -march=native -Wall -Wextra
SDL_CFLAGS := $(shell sdl2-config --cflags)
SDL_LIBS   := $(shell sdl2-config --libs)
LDLIBS  := $(SDL_LIBS) -lm -lpthread

blackhole: blackhole.c
	$(CC) $(CFLAGS) $(SDL_CFLAGS) -o $@ $< $(LDLIBS)

.PHONY: run clean

run: blackhole
	./blackhole

clean:
	rm -f blackhole *.ppm
