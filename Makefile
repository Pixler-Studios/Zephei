CC=gcc
CFLAGS=-O3 -std=c11 -march=native -mavx2 -mfma -fopenmp -fno-strict-aliasing -flto -Wall -Wextra -Isrc
LDFLAGS=-lm -pthread
SRC=src/main.c src/engine.c src/gguf.c src/matmul.c src/quant.c src/qwen35.c src/runtime.c src/tensor.c src/tokenizer.c
OBJ=$(SRC:.c=.o)
BIN=build/zephei

all: $(BIN)

$(BIN): $(SRC)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDFLAGS)

clean:
	rm -f $(BIN) src/*.o

.PHONY: all clean
