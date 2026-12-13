.PHONY: all test benchmark instances clean
all test benchmark instances clean:
	$(MAKE) -C sequential $@

.PHONY: mpi mpi-test mpi-clean
mpi:
	$(MAKE) -C mpi all

mpi-test: all
	$(MAKE) -C mpi test

mpi-clean:
	$(MAKE) -C mpi clean
