module ITensorNetworksNextTensorOperationsExt

using ITensorBase: AbstractITensor, ITensor, names, unnamed
using ITensorNetworksNext: ITensorNetworksNext
using TensorAlgebra: TensorOperationsContract, contractadd!
using TensorOperations: TensorOperations as TO

# The allocator `alg` contracts with, which the intermediates must also come from.
function contract_allocator(alg::TensorOperationsContract)
    return something(alg.allocator, TO.DefaultAllocator())
end
contract_backend(alg::TensorOperationsContract) = something(alg.backend, TO.DefaultBackend())

# As in `TO.ncon`, each intermediate is an allocator temporary, freed once the next step reads it.
function ITensorNetworksNext.prod_tensors!(
        alg::TensorOperationsContract, y, x, xs...; conjlist = falses(length(xs) + 1)
    )
    backend, allocator = contract_backend(alg), contract_allocator(alg)
    checkpoint = TO.allocator_checkpoint!(allocator)
    a, labels_a, conj_a = unnamed(x), names(x), first(conjlist)
    for (i, m) in enumerate(Base.front(xs))
        labels = [filter(∉(names(m)), labels_a); filter(∉(labels_a), names(m))]
        pA, pB, pAB = contract_perms(labels_a, names(m), labels)
        z = TO.tensoralloc_contract(
            promote_type(eltype(a), eltype(m)), a, pA, conj_a,
            unnamed(m), pB, conjlist[i + 1], pAB, Val(true), allocator
        )
        TO.tensorcontract!(
            z, a, pA, conj_a, unnamed(m), pB, conjlist[i + 1], pAB, true, false,
            backend, allocator
        )
        i > 1 && TO.tensorfree!(a, allocator)
        a, labels_a, conj_a = z, labels, false
    end
    pA, pB, pAB = contract_perms(labels_a, names(last(xs)), names(y))
    TO.tensorcontract!(
        unnamed(y), a, pA, conj_a, unnamed(last(xs)), pB, last(conjlist), pAB, true, false,
        backend, allocator
    )
    length(xs) > 1 && TO.tensorfree!(a, allocator)
    TO.allocator_reset!(allocator, checkpoint)
    return y
end

# `TO.contract_indices` on positions in `[labels_a; labels_b]`, since it allocates per
# element on tuples of index names.
function contract_perms(labels_a, labels_b, labels_c)
    all = [labels_a; labels_b]
    pos(ns) = Tuple(Int[findfirst(==(n), all) for n in ns])
    return TO.contract_indices(pos(labels_a), pos(labels_b), pos(labels_c))
end

# The labels after each absorption are worked out here, so that a method for the data's
# array type sees only arrays and labels.
function ITensorNetworksNext.absorb_matrices!(
        alg::TensorOperationsContract, t::AbstractITensor, matrices::AbstractITensor...;
        trailing = ()
    )
    isempty(matrices) && return t

    labels_dests = accumulate(matrices; init = names(t)) do labels, m
        k = findfirst(∈(names(m)), labels)
        return [labels[1:(k - 1)]; setdiff(names(m), labels); labels[(k + 1):end]]
    end
    issubset(trailing, last(labels_dests)) || throw(
        ArgumentError("`trailing` names $trailing are not all names of the product.")
    )
    labels_last = (filter(∉(trailing), last(labels_dests))..., trailing...)
    labels_dests = (Base.front(labels_dests)..., labels_last)

    a = ITensorNetworksNext.absorb_matrices!(
        alg, unnamed(t), names(t), unnamed.(matrices), names.(matrices), labels_dests
    )
    return ITensor(a, last(labels_dests))
end

# TensorOperations contracts only dense arrays; graded arrays, for example, are read element
# by element.
function ITensorNetworksNext.absorb_matrices!(
        alg::TensorOperationsContract, a::AbstractArray, labels_a,
        matrices::Tuple, labels_matrices::Tuple, labels_dests::Tuple
    )
    throw(
        ArgumentError(
            "`absorb_matrices!` with `TensorOperationsContract` needs dense arrays, got " *
                "$(typeof(a))."
        )
    )
end

function ITensorNetworksNext.check_input(
        ::typeof(ITensorNetworksNext.absorb_matrices!), alg::TensorOperationsContract,
        a::DenseArray, matrices::Tuple
    )
    for matrix in matrices
        if eltype(a) !== eltype(matrix)
            throw(
                ArgumentError(
                    "`absorb_matrices!` with `TensorOperationsContract` needs matrices of " *
                        "the array's element type $(eltype(a)), got $(eltype(matrix))."
                )
            )
        end
    end
    return nothing
end

# The product is formed in `a`'s memory and one allocator scratch array, freed on return,
# so each matrix must keep `a`'s length and element type, and `a` is returned reshaped.
function ITensorNetworksNext.absorb_matrices!(
        alg::TensorOperationsContract, a::DenseArray, labels_a,
        matrices::Tuple, labels_matrices::Tuple, labels_dests::Tuple
    )
    ITensorNetworksNext.check_input(ITensorNetworksNext.absorb_matrices!, alg, a, matrices)

    allocator = contract_allocator(alg)
    checkpoint = TO.allocator_checkpoint!(allocator)
    p = (ntuple(identity, ndims(a)), ())
    scratch = TO.tensoralloc_add(eltype(a), a, p, false, Val(true), allocator)

    x, other, labels_x = a, scratch, labels_a
    for (m, labels_m, labels_y) in zip(matrices, labels_matrices, labels_dests)
        dims_y = map(labels_y) do l
            k = findfirst(==(l), labels_x)
            return isnothing(k) ? size(m, findfirst(==(l), labels_m)) : size(x, k)
        end
        prod(dims_y) == length(a) || throw(
            ArgumentError(
                "`absorb_matrices!` with `TensorOperationsContract` needs matrices that " *
                    "keep the array's length, got size $(Tuple(dims_y)) from $(size(a))."
            )
        )
        y = reshape(other, Tuple(dims_y))

        # cuTENSOR 2.7 rejects outputs of 2^30 elements whose last extent has no small
        # factor, so those are written in blocks of the last leg, which `x` or `m` carries.
        if length(y) < 2^30
            contractadd!(y, labels_y, x, labels_x, m, labels_m, true, false; alg)
        else
            leg, ncols = last(labels_y), size(y, ndims(y))
            dim_x, dim_m = findfirst(==(leg), labels_x), findfirst(==(leg), labels_m)
            step = max(1, (2^30 - 1) ÷ (length(y) ÷ ncols))

            for cols in Iterators.partition(1:ncols, step)
                xb = isnothing(dim_x) ? x : selectdim(x, dim_x, cols)
                mb = isnothing(dim_m) ? m : selectdim(m, dim_m, cols)
                yb = selectdim(y, ndims(y), cols)
                contractadd!(yb, labels_y, xb, labels_x, mb, labels_m, true, false; alg)
            end
        end

        x, other, labels_x = y, x, labels_y
    end
    isodd(length(matrices)) && copyto!(a, x)

    TO.tensorfree!(scratch, allocator)
    TO.allocator_reset!(allocator, checkpoint)
    return reshape(a, size(x))
end

end
