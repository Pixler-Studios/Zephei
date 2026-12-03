CC ?= cc
AR ?= ar
RM ?= rm -f
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -march=native -mavx2 -mfma -pthread
LDFLAGS ?= -pthread
BUILD ?= build

OBJDIR := $(BUILD)/obj
SRCS := $(wildcard src/*.c)
OBJS := $(patsubst src/%.c,$(OBJDIR)/%.o,$(SRCS))
BIN := $(BUILD)/zephei

.PHONY: all clean info

all: $(BIN)

$(BIN): $(OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS)

$(OBJDIR)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Isrc -c -o $@ $<

info:
	@printf 'Sources: %s\nObjects: %s\nBinary: %s\n' "$(SRCS)" "$(OBJS)" "$(BIN)"

clean:
	$(RM) -r $(BUILD)
