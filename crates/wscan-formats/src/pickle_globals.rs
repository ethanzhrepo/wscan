//! Classification of the `module.name` symbols a pickle imports.
//!
//! The policy is allowlist-first: only symbols known to be inert are silent. Trusting whole
//! packages (`torch.*`, `numpy.*`) is not safe, because they re-export functions such as
//! `numpy.testing.runstring` that execute arbitrary code.

use wscan_core::Severity;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalClass {
    /// Exact symbol known to be inert during deserialization.
    Safe,
    /// A class from a well-known ML library: expected in full-object pickles, not individually vetted.
    LibraryClass,
    Flagged {
        severity: Severity,
        title: &'static str,
        zh: &'static str,
    },
}

const RCE_MODULE: GlobalClass = GlobalClass::Flagged {
    severity: Severity::Critical,
    title: "Arbitrary code execution via dangerous Python module in Pickle",
    zh: "Pickle 字节码导入了高危系统/网络/执行模块，加载时将直接触发任意代码执行 (RCE)",
};
const RCE_GADGET: GlobalClass = GlobalClass::Flagged {
    severity: Severity::Critical,
    title: "Arbitrary code execution / reflection gadget in Pickle",
    zh: "Pickle 字节码使用了高危内置执行函数或反射绕过 gadget，存在任意代码执行风险",
};
const RCE_DOTTED: GlobalClass = GlobalClass::Flagged {
    severity: Severity::Critical,
    title: "Pickle reaches a dangerous module through a dotted attribute path",
    zh: "Pickle 通过带点的属性路径，从看似正常的模块间接访问高危模块，属于绕过白名单的手法",
};
const SUSPICIOUS_STDLIB: GlobalClass = GlobalClass::Flagged {
    severity: Severity::High,
    title: "Suspicious Python module imported in Pickle",
    zh: "Pickle 字节码导入了非常规模块，常用于混淆、动态代码构造或逃逸检测",
};
const UNVETTED_FUNCTION: GlobalClass = GlobalClass::Flagged {
    severity: Severity::High,
    title: "Unvetted function imported in Pickle",
    zh: "Pickle 字节码导入了未经审核的函数（不在白名单内），加载时可能被直接调用",
};
const UNVETTED_CLASS: GlobalClass = GlobalClass::Flagged {
    severity: Severity::Medium,
    title: "Non-standard external module imported in Pickle",
    zh: "Pickle 字节码导入了非标准白名单模块，加载时可能执行未审计的第三方代码",
};

/// Importing anything from these top-level modules gives code execution, process, or network access.
const CRITICAL_MODULES: &[&str] = &[
    "os", "posix", "nt", "subprocess", "_posixsubprocess", "commands", "popen2", "pty", "runpy",
    "importlib", "imp", "_imp", "_frozen_importlib", "_frozen_importlib_external", "zipimport",
    "pkgutil", "ctypes", "_ctypes", "cffi", "marshal", "webbrowser", "socket", "_socket",
    "socketserver", "http", "httplib", "urllib", "urllib2", "requests", "httpx", "aiohttp",
    "ftplib", "smtplib", "telnetlib", "xmlrpc", "xmlrpclib", "pip", "ensurepip", "venv",
    "setuptools", "distutils", "shutil", "pdb", "bdb", "code", "codeop", "sys", "cProfile",
    "profile", "trace", "timeit", "doctest", "pydoc", "py_compile", "compileall", "idlelib",
    "lib2to3", "winreg", "_winreg", "_winapi",
];

/// Reflection and evaluation primitives, as fully-qualified names.
const CRITICAL_NAMES: &[&str] = &[
    "builtins.eval", "builtins.exec", "builtins.execfile", "builtins.__import__",
    "builtins.compile", "builtins.open", "builtins.getattr", "builtins.setattr",
    "builtins.delattr", "builtins.globals", "builtins.locals", "builtins.vars",
    "builtins.breakpoint", "builtins.input", "builtins.apply", "io.open", "_io.open",
    "_io.FileIO", "io.FileIO", "_pyio.open", "operator.attrgetter", "operator.methodcaller",
    "operator.call", "_operator.attrgetter", "_operator.methodcaller", "_operator.call",
    "functools.partial", "_functools.partial", "functools.reduce", "_functools.reduce",
    "torch.load", "torch.serialization.load", "torch.hub.load", "torch.jit.load",
    "torch.package.PackageImporter", "torch.utils.cpp_extension.load",
    "torch.utils.cpp_extension.load_inline", "numpy.load", "numpy.testing.runstring",
    "numpy.testing._private.utils.runstring", "numpy.testing.utils.runstring", "joblib.load",
    "joblib.numpy_pickle.load", "pandas.read_pickle", "pandas.io.pickle.read_pickle",
    "pandas.eval", "pickle.loads", "pickle.load", "_pickle.loads", "_pickle.load",
    "cPickle.loads", "cPickle.load", "dill.loads", "dill.load", "cloudpickle.loads",
    "cloudpickle.load", "uuid._get_command_stdout", "logging.config.listen",
];

/// Everything else in the standard library that is not explicitly allowlisted below.
const STDLIB_MODULES: &[&str] = &[
    "__future__", "_abc", "_aix_support", "_ast", "_asyncio", "_bisect", "_blake2", "_bz2",
    "_codecs", "_collections", "_collections_abc", "_compat_pickle", "_compression",
    "_contextvars", "_crypt", "_csv", "_curses", "_datetime", "_dbm", "_decimal", "_elementtree",
    "_functools", "_gdbm", "_hashlib", "_heapq", "_io", "_json", "_locale", "_lsprof", "_lzma",
    "_markupbase", "_md5", "_msi", "_multibytecodec", "_multiprocessing", "_opcode", "_operator",
    "_osx_support", "_overlapped", "_pickle", "_posixshmem", "_py_abc", "_pydatetime",
    "_pydecimal", "_pyio", "_pylong", "_pyrepl", "_queue", "_random", "_scproxy", "_sha1",
    "_signal", "_sitebuiltins", "_sqlite3", "_sre", "_ssl", "_stat", "_statistics", "_string",
    "_strptime", "_struct", "_symtable", "_thread", "_threading_local", "_tkinter", "_tokenize",
    "_tracemalloc", "_typing", "_uuid", "_warnings", "_weakref", "_weakrefset", "_wmi",
    "_zoneinfo", "abc", "aifc", "anydbm", "antigravity", "argparse", "array", "ast", "asyncio",
    "atexit", "audioop", "base64", "binascii", "bisect", "builtins", "bz2", "cPickle",
    "cStringIO", "calendar", "cgi", "cgitb", "chunk", "cloudpickle", "cmath", "cmd", "codecs",
    "collections", "colorsys", "concurrent", "configparser", "ConfigParser", "contextlib",
    "contextvars", "copy", "copyreg", "crypt", "csv", "curses", "dataclasses", "datetime", "dbm",
    "decimal", "difflib", "dill", "dis", "email", "encodings", "enum", "errno", "exceptions",
    "faulthandler", "fcntl", "filecmp", "fileinput", "fnmatch", "fractions", "functools", "gc",
    "genericpath", "getopt", "getpass", "gettext", "glob", "graphlib", "grp", "gzip", "hashlib",
    "heapq", "hmac", "html", "imaplib", "imghdr", "inspect", "io", "ipaddress", "itertools",
    "json", "keyword", "linecache", "locale", "logging", "lzma", "mailbox", "mailcap", "math",
    "mimetypes", "mmap", "modulefinder", "msilib", "msvcrt", "multiprocessing", "netrc", "nis",
    "nntplib", "ntpath", "nturl2path", "numbers", "opcode", "operator", "optparse",
    "ossaudiodev", "pathlib", "pickle", "pickletools", "pipes", "platform", "plistlib", "poplib",
    "posixpath", "pprint", "pstats", "pwd", "pyclbr", "pyexpat", "Queue", "queue", "quopri",
    "random", "re", "readline", "reprlib", "resource", "rlcompleter", "sched", "secrets",
    "select", "selectors", "shelve", "shlex", "signal", "site", "smtpd", "sndhdr", "spwd",
    "sqlite3", "sre_compile", "sre_constants", "sre_parse", "ssl", "stat", "statistics",
    "string", "StringIO", "stringprep", "struct", "sunau", "symtable", "sysconfig", "syslog",
    "tabnanny", "tarfile", "tempfile", "termios", "test", "textwrap", "threading", "time",
    "tkinter", "Tkinter", "token", "tokenize", "tomllib", "traceback", "tracemalloc", "tty",
    "turtle", "turtledemo", "types", "typing", "unicodedata", "unittest", "UserDict", "UserList",
    "UserString", "uu", "uuid", "warnings", "wave", "weakref", "whichdb", "winsound", "wsgiref",
    "xdrlib", "xml", "zipapp", "zipfile", "zlib", "zoneinfo",
];

const SAFE_NAMES: &[&str] = &[
    // stdlib value types
    "_codecs.encode", "copyreg._reconstructor", "copyreg.__newobj__", "copyreg.__newobj_ex__",
    "collections.OrderedDict", "collections.Counter", "collections.defaultdict",
    "collections.deque", "datetime.datetime", "datetime.date", "datetime.time",
    "datetime.timedelta", "datetime.timezone", "decimal.Decimal", "fractions.Fraction",
    "uuid.UUID", "uuid.SafeUUID", "pathlib.Path", "pathlib.PosixPath", "pathlib.WindowsPath",
    "pathlib.PurePath", "pathlib.PurePosixPath", "pathlib.PureWindowsPath",
    "pathlib._local.PosixPath", "pathlib._local.WindowsPath", "pathlib._local.Path",
    "argparse.Namespace", "types.SimpleNamespace", "re._compile", "array.array",
    "array._array_reconstructor", "zoneinfo.ZoneInfo._unpickle",
    "builtins.set", "builtins.frozenset", "builtins.dict", "builtins.list", "builtins.tuple",
    "builtins.int", "builtins.long", "builtins.float", "builtins.complex", "builtins.bool",
    "builtins.bytes", "builtins.bytearray", "builtins.str", "builtins.unicode",
    "builtins.slice", "builtins.range", "builtins.xrange", "builtins.object", "builtins.NoneType",
    "builtins.Ellipsis", "builtins.NotImplemented",
    // numpy
    "numpy.ndarray", "numpy.dtype", "numpy.matrix", "numpy.recarray", "numpy.record",
    "numpy.core.multiarray._reconstruct", "numpy.core.multiarray.scalar",
    "numpy._core.multiarray._reconstruct", "numpy._core.multiarray.scalar",
    "numpy.core.numeric._frombuffer", "numpy._core.numeric._frombuffer",
    "numpy.matrixlib.defmatrix.matrix", "numpy.ma.core._mareconstruct",
    "numpy.ma.core.MaskedArray", "numpy.rec.recarray",
    // torch
    "torch.Size", "torch.device", "torch.Generator", "torch.nn.parameter.Parameter",
    "torch.nn.parameter.Buffer", "torch.nn.parameter.UninitializedParameter",
    "torch.nn.parameter.UninitializedBuffer", "torch.nn.Parameter", "torch.storage.TypedStorage",
    "torch.storage.UntypedStorage", "torch.storage._TypedStorage",
    "torch.storage._UntypedStorage", "torch.storage._LegacyStorage",
    "torch.serialization._get_layout", "torch._tensor._rebuild_from_type_v2",
    "torch._tensor._rebuild_from_type", "torch.per_channel_affine",
    "torch.per_channel_affine_float_qparams", "torch.per_channel_symmetric",
    "torch.per_tensor_affine", "torch.per_tensor_symmetric", "torch.strided",
    "torch.sparse_coo", "torch.sparse_csr", "torch.sparse_csc", "torch.sparse_bsr",
    "torch.sparse_bsc", "torch.contiguous_format", "torch.channels_last",
    "torch.channels_last_3d", "torch.preserve_format", "torch.jit._pickle.build_intlist",
    "torch.jit._pickle.build_tensorlist", "torch.jit._pickle.build_doublelist",
    "torch.jit._pickle.build_boollist", "torch.jit._pickle.restore_type_tag",
    "torch.jit._pickle.build_tensor_from_id",
    // pandas / scipy reconstruction helpers
    "pandas._libs.internals._unpickle_block", "pandas.core.internals.blocks.new_block",
    "pandas.core.indexes.base._new_Index", "pandas.core.indexes.datetimes._new_DatetimeIndex",
    "pandas._libs.tslibs.timestamps._unpickle_timestamp",
    "pandas._libs.tslibs.timedeltas._timedelta_unpickle",
];

const NUMERIC_TYPES: &[&str] = &[
    "bool", "bool_", "int8", "int16", "int32", "int64", "intc", "intp", "int_", "longlong",
    "uint8", "uint16", "uint32", "uint64", "uintc", "uintp", "uint", "ulonglong", "float16",
    "float32", "float64", "float96", "float128", "half", "single", "double", "longdouble",
    "float_", "bfloat16", "complex32", "complex64", "complex128", "complex256", "clongdouble",
    "str_", "bytes_", "unicode_", "string_", "object_", "void", "datetime64", "timedelta64",
    "qint8", "quint8", "qint32", "quint4x2", "quint2x4", "bits8", "bits16", "bits1x8", "bits2x4",
    "bits4x2", "float", "int", "long", "short", "cfloat", "cdouble", "chalf",
];

/// Libraries whose *classes* are routinely pickled as part of full-object checkpoints.
const LIBRARY_PACKAGES: &[&str] = &[
    "transformers", "safetensors", "sentencepiece", "tokenizers", "sklearn", "scipy", "pandas",
    "PIL", "omegaconf", "pytorch_lightning", "lightning", "accelerate", "peft", "joblib",
];

/// Parts of torch / numpy whose classes are plain layers, optimizers or value types.
const LIBRARY_CLASS_PREFIXES: &[&str] = &[
    "torch.nn.", "torch.optim.", "torch.distributions.", "torch.ao.nn.", "torch.ao.quantization.",
    "torch.quantization.", "torch.utils.data.sampler", "torch.utils.data.dataset", "torch.fx.graph",
    "torchvision.models.", "torchvision.ops.", "torchvision.transforms.", "numpy.random.",
    "numpy.dtypes", "numpy.polynomial.",
];

fn looks_like_class(name: &str) -> bool {
    name.trim_start_matches('_')
        .chars()
        .next()
        .is_some_and(|c| c.is_uppercase())
}

fn is_builtin_module(m: &str) -> bool {
    matches!(m, "builtins" | "__builtin__" | "__builtins__")
}

/// Undo the Python 2 → 3 renames `pickle` applies itself, so one table covers both spellings.
fn canonical_module(module: &str) -> &str {
    match module {
        "__builtin__" | "__builtins__" => "builtins",
        "copy_reg" => "copyreg",
        other => other,
    }
}

fn is_safe_symbol(module: &str, name: &str, full: &str) -> bool {
    if SAFE_NAMES.contains(&full) {
        return true;
    }
    match module {
        "numpy" => NUMERIC_TYPES.contains(&name),
        "torch" => {
            NUMERIC_TYPES.contains(&name)
                || is_tensor_type(name)
                || is_sized_dtype(name)
        }
        "torch.cuda" | "torch.sparse" | "torch.cuda.sparse" => is_tensor_type(name),
        "torch._utils" => name.starts_with("_rebuild_"),
        "numpy.random._pickle" => name.starts_with("__") && name.ends_with("_ctor"),
        _ => false,
    }
}

fn is_tensor_type(name: &str) -> bool {
    looks_like_class(name)
        && name.chars().all(|c| c.is_ascii_alphanumeric())
        && (name.ends_with("Storage") || name.ends_with("Tensor"))
}

/// `int4`, `uint7`, `float8_e4m3fn`, ...
fn is_sized_dtype(name: &str) -> bool {
    let rest = ["uint", "int", "float8_e"]
        .iter()
        .find_map(|p| name.strip_prefix(p));
    rest.is_some_and(|r| {
        r.starts_with(|c: char| c.is_ascii_digit()) && r.chars().all(|c| c.is_ascii_alphanumeric())
    })
}

pub fn classify_global(module: &str, name: &str) -> GlobalClass {
    let module = canonical_module(module.trim());
    let name = name.trim();
    let full = format!("{}.{}", module, name);
    let top = module.split('.').next().unwrap_or(module);

    if is_safe_symbol(module, name, &full) {
        return GlobalClass::Safe;
    }
    if CRITICAL_MODULES.contains(&top) {
        return RCE_MODULE;
    }
    if CRITICAL_NAMES.contains(&full.as_str()) {
        return RCE_GADGET;
    }

    // Protocol 4+ resolves dotted names attribute by attribute, so `torch.serialization` +
    // `os.system` is simply `os.system`. A bare module name (`os`) hands over the module object.
    let parts: Vec<&str> = name.split('.').collect();
    let reaches_critical = parts.iter().enumerate().any(|(i, p)| {
        CRITICAL_MODULES.contains(p)
            || is_builtin_module(p)
            || matches!(
                *p,
                "__globals__" | "__dict__" | "__class__" | "__subclasses__" | "__getattribute__"
                    | "__import__" | "__mro__" | "__bases__" | "__base__" | "__init__" | "__code__"
            )
            || (i > 0 && matches!(*p, "eval" | "exec" | "system" | "popen"))
    });
    if reaches_critical {
        return RCE_DOTTED;
    }
    if parts.len() > 1 {
        // `eval.__call__`, `partial.func` and friends: judge the first component on its own.
        if let GlobalClass::Flagged {
            severity: Severity::Critical,
            ..
        } = classify_global(module, parts[0])
        {
            return RCE_GADGET;
        }
        if !parts.iter().all(|p| looks_like_class(p)) {
            return UNVETTED_FUNCTION;
        }
    }

    let is_class = parts.iter().all(|p| looks_like_class(p));
    if STDLIB_MODULES.contains(&top) {
        return SUSPICIOUS_STDLIB;
    }

    // TorchScript archives reference compiled classes that only the C++ unpickler can resolve.
    if top == "__torch__" {
        return GlobalClass::LibraryClass;
    }

    if is_class
        && (LIBRARY_PACKAGES.contains(&top)
            || LIBRARY_CLASS_PREFIXES.iter().any(|p| module.starts_with(p)))
    {
        return GlobalClass::LibraryClass;
    }
    if name.starts_with("__pyx_unpickle_")
        && matches!(top, "sklearn" | "scipy" | "pandas" | "numpy")
    {
        return GlobalClass::LibraryClass;
    }
    // Pure math functions referenced as activation attributes of pickled modules.
    if module == "torch.nn.functional" || module == "torch._C._nn" {
        return GlobalClass::LibraryClass;
    }
    if module.starts_with("scipy.sparse") && (name.ends_with("_matrix") || name.ends_with("_array")) {
        return GlobalClass::LibraryClass;
    }

    let generic_executor = matches!(
        name,
        "load" | "loads" | "eval" | "exec" | "run" | "call" | "system" | "popen"
    );
    if is_class || (matches!(top, "sklearn" | "scipy") && !generic_executor) {
        UNVETTED_CLASS
    } else {
        UNVETTED_FUNCTION
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn severity(module: &str, name: &str) -> Option<Severity> {
        match classify_global(module, name) {
            GlobalClass::Flagged { severity, .. } => Some(severity),
            _ => None,
        }
    }

    #[test]
    fn code_execution_symbols_are_critical() {
        for (m, n) in [
            ("os", "system"),
            ("posix", "system"),
            ("__builtin__", "eval"),
            ("builtins", "eval.__call__"),
            ("cProfile", "run"),
            ("numpy.testing", "runstring"),
            ("torch.serialization", "os.system"),
            ("torch", "serialization.os.system"),
            ("torch.serialization", "os"),
            ("collections", "OrderedDict.__init__.__globals__"),
            ("pkgutil", "resolve_name"),
            ("_operator", "attrgetter"),
        ] {
            assert_eq!(severity(m, n), Some(Severity::Critical), "{m}.{n}");
        }
    }

    #[test]
    fn unvetted_functions_in_trusted_packages_are_not_silent() {
        for (m, n) in [
            ("torch.jit.unsupported_tensor_ops", "execWrapper"),
            ("torch.utils.bottleneck.__main__", "run_cprofile"),
            ("numpy.f2py.crackfortran", "getlincoef"),
            ("torch.fx.experimental.symbolic_shapes", "ShapeEnv.evaluate_guards_for_args"),
            ("transformers.utils", "cached_file"),
        ] {
            assert!(severity(m, n) >= Some(Severity::High), "{m}.{n}");
        }
    }

    #[test]
    fn ordinary_checkpoint_symbols_are_silent() {
        for (m, n) in [
            ("torch._utils", "_rebuild_tensor_v2"),
            ("torch", "FloatStorage"),
            ("torch", "bfloat16"),
            ("torch", "float8_e4m3fn"),
            ("torch", "uint4"),
            ("collections", "OrderedDict"),
            ("_codecs", "encode"),
            ("copy_reg", "_reconstructor"),
            ("__builtin__", "set"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy", "dtype"),
            ("numpy.random._pickle", "__randomstate_ctor"),
        ] {
            assert_eq!(classify_global(m, n), GlobalClass::Safe, "{m}.{n}");
        }
        for (m, n) in [
            ("torch.nn.modules.linear", "Linear"),
            ("sklearn.linear_model._logistic", "LogisticRegression"),
            ("transformers.training_args", "TrainingArguments"),
        ] {
            assert_eq!(classify_global(m, n), GlobalClass::LibraryClass, "{m}.{n}");
        }
    }
}
