.PHONY: all test benchmark instances clean
all test benchmark instances clean:
	$(MAKE) -C sequential $@
