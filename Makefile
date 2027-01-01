# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

.PHONY: build build_mkl build_cuda build_inplace build_inplace_mkl build_inplace_cuda clean clean-doc clang-format doc mypy pycodestyle pylint pytest black

build_inplace:
	python setup.py build_ext -j8 -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=TRUE --inplace ${flags}

build_inplace_mkl:
	make build_inplace flags="-DRPU_BLAS=MKL -DMKLROOT=${MKLROOT} -DINTEL_MKL_DIR=${MKLROOT} -DCMAKE_LIBRARY_PATH=${CONDA_PREFIX}/lib -DCMAKE_INCLUDE_PATH=${CONDA_PREFIX}/include ${flags}"

build:
	python setup.py install --user -j8 -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=TRUE  ${flags}

build_mkl:
	make build flags="-DRPU_BLAS=MKL -DINTEL_MKL_DIR=${MKLROOT}  ${flags}"

build_cuda:
	make build_mkl flags="-DUSE_CUDA=ON ${flags}"

build_inplace_cuda:
	make build_inplace_mkl flags="-DUSE_CUDA=ON ${flags}"

clean:
	python setup.py clean --all
	rm -rf _skbuild
	rm -f src/aihwkit/simulator/rpu_base*.so
	rm -f src/aihwkit/extension/*.so

clean-doc:
	cd docs && make clean

clang-format:
	git ls-files | grep -E ".*\.(cu|h|cpp)$$" | xargs clang-format -i

doc:
	cd docs && make html

mypy:
	mypy --show-error-codes src/

pycodestyle:
	pycodestyle src/ tests/ examples/

pylint:
	PYTHONPATH=src/ git ls-files | grep -E ".*\.py$$" | grep -v "pb2\.py$$" | xargs  pylint -rn --disable=all --enable=E

pytest:
	PYTHONPATH=src/ pytest -v -s tests/

black:
	git ls-files | grep \.py$$ | xargs black -t py310 -C --config .black

.PHONY: cpp_tests
cpp_tests:
	cmake -S . -B _skbuild/cpp_tests -DCMAKE_BUILD_TYPE=Release -DBUILD_TEST=ON -DPYTHON_EXECUTABLE=$$(which python) -DTorch_DIR=$$(python -c "import torch; print(torch.__path__[0])")/share/cmake/Torch ${flags}
	cmake --build _skbuild/cpp_tests --target cpp_tests -j8
	ctest --test-dir _skbuild/cpp_tests --output-on-failure
