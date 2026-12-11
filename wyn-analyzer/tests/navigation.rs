use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, ChildStdout, Command, Stdio},
};
use tower_lsp::lsp_types::Url;

struct Client {
    child: Child,
    output: BufReader<ChildStdout>,
    sequence: u64,
    pending: Vec<Value>,
}
impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Client {
    fn new() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_wyn-analyzer"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            output,
            sequence: 0,
            pending: vec![],
        }
    }
    fn read(&mut self) -> Value {
        let mut length = None;
        loop {
            let mut header = String::new();
            assert_ne!(
                self.output.read_line(&mut header).unwrap(),
                0,
                "analyzer closed stdout"
            );
            if header.trim().is_empty() {
                break;
            }
            let (k, v) = header.split_once(':').unwrap();
            if k.eq_ignore_ascii_case("content-length") {
                length = Some(v.trim().parse::<usize>().unwrap());
            }
        }
        let mut body = vec![0; length.unwrap()];
        self.output.read_exact(&mut body).unwrap();
        serde_json::from_slice(&body).unwrap()
    }
    fn receive(&mut self, predicate: impl Fn(&Value) -> bool) -> Value {
        if let Some(i) = self.pending.iter().position(&predicate) {
            return self.pending.remove(i);
        }
        loop {
            let value = self.read();
            if predicate(&value) {
                return value;
            }
            self.pending.push(value);
        }
    }
    fn send(&mut self, method: &str, params: Value, id: Option<u64>) {
        let mut message = json!({"jsonrpc":"2.0","method":method});
        if !params.is_null() {
            message["params"] = params;
        }
        if let Some(id) = id {
            message["id"] = json!(id);
        }
        let body = serde_json::to_vec(&message).unwrap();
        let stdin = self.child.stdin.as_mut().unwrap();
        write!(stdin, "Content-Length: {}\r\n\r\n", body.len()).unwrap();
        stdin.write_all(&body).unwrap();
        stdin.flush().unwrap();
    }
    fn request(&mut self, method: &str, params: Value) -> Value {
        self.sequence += 1;
        let id = self.sequence;
        self.send(method, params, Some(id));
        let reply = self.receive(|v| v.get("id") == Some(&json!(id)));
        assert!(reply.get("error").is_none(), "{reply}");
        reply["result"].clone()
    }
    fn diagnostics(&mut self, uri: &str, version: usize) -> Value {
        self.receive(|v| {
            v["method"] == "textDocument/publishDiagnostics"
                && v["params"]["uri"] == uri
                && v["params"]["version"] == version
        })["params"]["diagnostics"]
            .clone()
    }
    fn open(&mut self, uri: &str, text: &str) -> Value {
        self.send(
            "textDocument/didOpen",
            json!({"textDocument":{"uri":uri,"languageId":"wyn","version":1,"text":text}}),
            None,
        );
        self.diagnostics(uri, 1)
    }
    fn change(&mut self, uri: &str, text: &str, version: usize) -> Value {
        self.send(
            "textDocument/didChange",
            json!({"textDocument":{"uri":uri,"version":version},"contentChanges":[{"text":text}]}),
            None,
        );
        self.diagnostics(uri, version)
    }
    fn at(&mut self, method: &str, uri: &str, source: &str, needle: &str, context: Value) -> Value {
        let prefix = source.split_once(needle).unwrap().0;
        let line = prefix.bytes().filter(|&b| b == b'\n').count();
        let column = prefix.rsplit('\n').next().unwrap().encode_utf16().count();
        let mut params = json!({"textDocument":{"uri":uri},"position":{"line":line,"character":column}});
        if !context.is_null() {
            params["context"] = context;
        }
        self.request(&format!("textDocument/{method}"), params)
    }
}
fn uri(path: &Path) -> String {
    Url::from_file_path(path).unwrap().to_string()
}
fn labels(list: &Value, label: &str) -> bool {
    list.as_array().unwrap().iter().any(|v| v["label"] == label)
}
fn ref_uris(list: &Value) -> Vec<&str> {
    let mut v = list.as_array().unwrap().iter().map(|r| r["uri"].as_str().unwrap()).collect::<Vec<_>>();
    v.sort();
    v
}

#[test]
fn package_navigation_and_unsaved_edits() {
    let dir = tempfile::tempdir().unwrap();
    let root = fs::canonicalize(dir.path()).unwrap();
    for name in ["app", "math"] {
        fs::create_dir_all(root.join(name).join("src")).unwrap();
        let mut manifest=format!("manifest-version = 1\n[package]\nname = \"manual/{name}\"\nversion = \"v1.0.0\"\nwyn = \"v0.1.0\"\nlibrary = \"src/lib.wyn\"\n");
        if name == "app" {
            manifest.push_str("[dependencies]\nmath = { package = \"manual/math\", version = \"v1.0.0\", path = \"../math\" }\n");
        }
        fs::write(root.join(name).join("wyn.toml"), manifest).unwrap();
    }
    let library = "def double(value: i32) i32 = value + value\n";
    let source = "module Math = import \"pkg:math\"\nentry main(value: i32) i32 = Math.double(value)\n";
    let put = |path: &str, source: &str| {
        let p = root.join(path);
        fs::write(&p, source).unwrap();
        uri(&p)
    };
    let lib = put("math/src/lib.wyn", library);
    let app = put("app/src/lib.wyn", source);
    let other = put(
        "app/src/other.wyn",
        "module Other = import \"pkg:math\"\ndef caller(value: i32) i32 = Other.double(value)\n",
    );
    let mut client = Client::new();
    client.request(
        "initialize",
        json!({"processId":null,"rootUri":uri(&root.join("app")),"capabilities":{}}),
    );
    client.send("initialized", json!({}), None);
    assert_eq!(client.open(&app, source), json!([]));
    let pos = json!({"line":0,"character":4});
    let definition = client.at("definition", &app, source, "double(value)", Value::Null);
    assert_eq!(definition["uri"], lib);
    assert_eq!(
        definition["range"],
        json!({"start":pos,"end":{"line":0,"character":10}})
    );
    let no_decl = json!({"includeDeclaration":false});
    assert_eq!(
        ref_uris(&client.at("references", &app, source, "double(value)", no_decl.clone())),
        [app.as_str(), other.as_str()]
    );
    let declared = client.at(
        "references",
        &app,
        source,
        "double(value)",
        json!({"includeDeclaration":true}),
    );
    assert_eq!(ref_uris(&declared).len(), 3);
    assert!(ref_uris(&declared).contains(&lib.as_str()));
    assert!(
        client.at("signatureHelp", &app, source, "value)\n", Value::Null)["signatures"][0]["label"]
            .as_str()
            .unwrap()
            .contains("i32")
    );
    assert!(!client.at("hover", &app, source, "double(value)", Value::Null).is_null());
    let incomplete = source.replace("Math.double(value)", "Math.");
    assert_ne!(client.change(&app, &incomplete, 2), json!([]));
    let completion=client.request("textDocument/completion",json!({"textDocument":{"uri":app},"position":{"line":1,"character":incomplete.lines().nth(1).unwrap().len()},"context":{"triggerKind":2,"triggerCharacter":"."}}));
    assert!(labels(&completion, "double"));
    assert_eq!(client.change(&app, source, 3), json!([]));
    let moved = format!("-- unsaved dependency\n{library}");
    assert_eq!(client.open(&lib, &moved), json!([]));
    assert_eq!(
        client.at("definition", &app, source, "double(value)", Value::Null)["range"]["start"]["line"],
        1
    );
    assert_eq!(
        ref_uris(&client.at("references", &lib, &moved, "double(value:", no_decl.clone())),
        [app.as_str(), other.as_str()]
    );
    let incompatible = moved.replace("i32", "bool").replace("value + value", "value");
    assert_eq!(client.change(&lib, &incompatible, 2), json!([]));
    // A successful refresh after opening the unsaved, compatible definition may
    // precede the diagnostic for its incompatible edit.
    client.receive(|v| {
        v["method"] == "textDocument/publishDiagnostics"
            && v["params"]["uri"] == app
            && v["params"]["diagnostics"].as_array().is_some_and(|a| !a.is_empty())
    });
    client
        .pending
        .retain(|v| !(v["method"] == "textDocument/publishDiagnostics" && v["params"]["uri"] == app));
    client.send("textDocument/didClose", json!({"textDocument":{"uri":lib}}), None);
    client.receive(|v| {
        v["method"] == "textDocument/publishDiagnostics"
            && v["params"]["uri"] == app
            && v["params"]["diagnostics"] == json!([])
    });
    let local_source = "def first(value: i32) i32 = value\ndef second(value: i32) i32 = first(value)\n";
    let local = put("app/src/local.wyn", local_source);
    assert_eq!(client.open(&local, local_source), json!([]));
    let refs = client.at("references", &local, local_source, "value: i32", no_decl.clone());
    assert_eq!(refs.as_array().unwrap().len(), 1);
    assert_eq!(refs[0]["range"]["start"]["line"], 0);
    assert_eq!(
        client.at("definition", &local, local_source, "first(value)", Value::Null)["range"]["start"],
        pos
    );
    let constants = "def amount: i32 = 42\nentry main(value: i32) i32 = value + amount + amount\n";
    assert_eq!(client.change(&local, constants, 2), json!([]));
    assert_eq!(
        client.at("references", &local, constants, "amount:", no_decl).as_array().unwrap().len(),
        2
    );
    assert_eq!(
        client.at("definition", &local, constants, "amount + amount", Value::Null)["range"]["start"],
        pos
    );
    let indices = "entry indices() []i32 = iota(4)\n";
    let iota = uri(&root.join("app/src/iota.wyn"));
    assert_eq!(client.open(&iota, indices), json!([]));
    assert!(
        client.at("hover", &iota, indices, "iota", Value::Null)["contents"]["value"]
            .as_str()
            .unwrap()
            .contains("i32")
    );
    assert!(
        client.at("signatureHelp", &iota, indices, "4)", Value::Null)["signatures"][0]["label"]
            .as_str()
            .unwrap()
            .contains("i32")
    );
    let partial = uri(&root.join("app/src/partial.wyn"));
    let bad = "entry indices() []i32 = iot\n";
    assert_ne!(client.open(&partial, bad), json!([]));
    assert!(labels(
        &client.at("completion", &partial, bad, "iot", Value::Null),
        "iota"
    ));
    for (version, edit) in [
        (2, "entry indices() []i32 = iota(\n"),
        (3, "entry indices() []i32 = iota(true)\n"),
    ] {
        assert_ne!(client.change(&iota, edit, version), json!([]));
        assert!(labels(
            &client.at("completion", &iota, edit, "iota", Value::Null),
            "iota"
        ));
    }
    assert_eq!(client.change(&iota, indices, 4), json!([]));
    client.request("shutdown", Value::Null);
    client.send("exit", Value::Null, None);
    drop(client.child.stdin.take());
    assert!(client.child.wait().unwrap().success());
}
