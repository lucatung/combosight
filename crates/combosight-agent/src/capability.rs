//! Declarative capability descriptors and the catalogue that validates proposals against them.
//!
//! A descriptor names an operation the host is willing to expose and gives it a JSON Schema 2020-12
//! object schema; it never carries an implementation. Passing validation only means a request is
//! well-formed, not that the host permits it now — the host stays the final authority.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::schema::SchemaError;

/// The only JSON Schema dialect descriptors accept: a schema that sets `$schema` must use this
/// value.
pub const SCHEMA_DIALECT: &str = "https://json-schema.org/draft/2020-12/schema";

/// A declarative description of one operation the host is willing to expose. It carries no
/// implementation; the host maps [`id`](Self::id) to its own code.
///
/// Build one with a struct literal that names the four identity fields and uses
/// `..CapabilityDescriptor::default()` for metadata that matches the defaults: no cancellation or
/// progress.
///
/// `supports_cancellation` and `supports_progress` are metadata for the host; the agent does not
/// act on them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapabilityDescriptor {
    /// Two or more dot-separated segments of ASCII letters, digits, and underscores, such as
    /// `viewer.set_color`. Checked by [`Catalogue::register`](Catalogue::register).
    pub id: String,
    /// Compared for exact equality when validating a request against the catalogue.
    pub version: String,
    /// Shown to the model; it must not be blank. Say what a completed request returns, because
    /// outputs have no schema.
    pub description: String,
    /// JSON Schema 2020-12 for the request input. Its root must have `"type": "object"`.
    pub input_schema: Json,
    pub supports_cancellation: bool,
    pub supports_progress: bool,
}

impl Default for CapabilityDescriptor {
    fn default() -> Self {
        Self {
            id: String::new(),
            version: String::new(),
            description: String::new(),
            input_schema: Json::Null,
            supports_cancellation: false,
            supports_progress: false,
        }
    }
}

/// An opaque identifier for a host-owned object.
#[derive(
    Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize, JsonSchema,
)]
#[schemars(deny_unknown_fields)]
pub struct ResourceRef {
    /// The kind of host object, such as a track or a layer.
    #[schemars(length(min = 1))]
    pub kind: String,
    /// The host's identifier for the object.
    #[schemars(length(min = 1))]
    pub id: String,
    /// Which instance of the host the identifier belongs to, if it needs one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub scope: Option<String>,
}

impl ResourceRef {
    /// Schema for a reference to one resource kind, for use inside capability schemas.
    pub fn schema(kind: &str) -> Json {
        let text = json!({"type": "string", "minLength": 1});
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["kind", "id"],
            "properties": {"kind": {"const": kind}, "id": text, "scope": text}
        })
    }
}

/// Why a descriptor was refused or a request was not valid against the catalogue.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityErrorKind {
    /// The descriptor is malformed, or a schema is unsupported or does not compile.
    InvalidDescriptor,
    /// A capability with the same ID is already registered.
    Duplicate,
    /// No capability is registered under the ID.
    NotFound,
    /// The capability exists, but at a different version than the one requested.
    VersionMismatch,
    /// The input does not satisfy the capability's input schema.
    InvalidInput,
    /// The output exceeds the size limit.
    InvalidOutput,
}

/// A structured capability or validation failure. `message` is meant for people and the model,
/// not for matching; branch on `kind`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CapabilityError {
    pub kind: CapabilityErrorKind,
    pub message: String,
}

impl CapabilityError {
    /// Creates an error of the given kind.
    pub fn new(kind: CapabilityErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl fmt::Display for CapabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for CapabilityError {}

impl From<SchemaError> for CapabilityError {
    fn from(error: SchemaError) -> Self {
        Self::new(CapabilityErrorKind::InvalidDescriptor, error.to_string())
    }
}

/// One registered descriptor with its compiled schemas.
struct Entry {
    descriptor: CapabilityDescriptor,
    input: jsonschema::Validator,
}

/// Registered descriptors with compiled schemas. Cloning shares the compiled entries.
#[derive(Clone, Default)]
pub struct Catalogue {
    entries: BTreeMap<String, Arc<Entry>>,
}

impl Catalogue {
    /// Creates an empty catalogue.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a descriptor and compiles its schemas.
    ///
    /// Fails, leaving the catalogue unchanged, with [`CapabilityErrorKind::Duplicate`] if the ID is
    /// taken, or [`CapabilityErrorKind::InvalidDescriptor`] if the ID, version, or description is
    /// malformed, the input schema is not an object schema, or a schema uses another dialect or
    /// does not compile.
    pub fn register(&mut self, descriptor: CapabilityDescriptor) -> Result<(), CapabilityError> {
        // Checked before the descriptor's own validity so a re-registered ID reports Duplicate.
        if self.entries.contains_key(&descriptor.id) {
            return Err(CapabilityError::new(
                CapabilityErrorKind::Duplicate,
                format!("duplicate capability ID {}", descriptor.id),
            ));
        }
        if !valid_id(&descriptor.id)
            || descriptor.version.trim().is_empty()
            || descriptor.description.trim().is_empty()
        {
            return Err(CapabilityError::new(
                CapabilityErrorKind::InvalidDescriptor,
                "capability needs a namespaced ID, a version, and a description",
            ));
        }
        // The schema becomes the model's tool parameters, which are always a JSON object.
        if descriptor.input_schema.get("type") != Some(&json!("object")) {
            return Err(CapabilityError::new(
                CapabilityErrorKind::InvalidDescriptor,
                "input schema must describe a JSON object",
            ));
        }
        let input = compile_schema(&descriptor.input_schema)?;
        self.entries
            .insert(descriptor.id.clone(), Arc::new(Entry { descriptor, input }));
        Ok(())
    }

    /// Looks up a descriptor by ID, whatever its version.
    pub fn get(&self, id: &str) -> Option<&CapabilityDescriptor> {
        self.entries.get(id).map(|entry| &entry.descriptor)
    }

    /// Iterates descriptors in ascending ID order.
    pub fn descriptors(&self) -> impl Iterator<Item = &CapabilityDescriptor> {
        self.entries.values().map(|entry| &entry.descriptor)
    }

    /// The number of registered capabilities.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no capability is registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Checks `input` against the input schema of capability `id` at exactly `version`.
    ///
    /// Returns the matching descriptor, or [`CapabilityErrorKind::NotFound`],
    /// [`CapabilityErrorKind::VersionMismatch`], or [`CapabilityErrorKind::InvalidInput`] naming the
    /// JSON pointer of the first violation.
    pub fn validate_input(
        &self,
        id: &str,
        version: &str,
        input: &Json,
    ) -> Result<&CapabilityDescriptor, CapabilityError> {
        let entry = self.entry(id, version)?;
        check(&entry.input, input)?;
        Ok(&entry.descriptor)
    }

    fn entry(&self, id: &str, version: &str) -> Result<&Entry, CapabilityError> {
        let entry = self.entries.get(id).ok_or_else(|| {
            CapabilityError::new(
                CapabilityErrorKind::NotFound,
                format!("unknown capability {id}"),
            )
        })?;
        if entry.descriptor.version != version {
            return Err(CapabilityError::new(
                CapabilityErrorKind::VersionMismatch,
                format!(
                    "{id} is registered at version {}, not {version}",
                    entry.descriptor.version
                ),
            ));
        }
        Ok(entry)
    }
}

// IDs become tool names with each `.` mapped to `__`, so segments are limited to characters that
// providers accept in tool names.
fn valid_id(id: &str) -> bool {
    let parts: Vec<_> = id.split('.').collect();
    parts.len() >= 2
        && parts.iter().all(|part| {
            !part.is_empty()
                && part
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        })
}

fn compile_schema(schema: &Json) -> Result<jsonschema::Validator, CapabilityError> {
    // The validator below is always 2020-12, so a schema declaring another dialect would be
    // silently judged by the wrong rules.
    if let Some(dialect) = schema.get("$schema")
        && dialect.as_str() != Some(SCHEMA_DIALECT)
    {
        return Err(CapabilityError::new(
            CapabilityErrorKind::InvalidDescriptor,
            "schemas must use JSON Schema 2020-12",
        ));
    }
    jsonschema::draft202012::new(schema).map_err(|error| {
        CapabilityError::new(CapabilityErrorKind::InvalidDescriptor, error.to_string())
    })
}

fn check(validator: &jsonschema::Validator, value: &Json) -> Result<(), CapabilityError> {
    validator.validate(value).map_err(|error| {
        let path = error.instance_path().to_string();
        let location = if path.is_empty() { "/" } else { &path };
        CapabilityError::new(
            CapabilityErrorKind::InvalidInput,
            format!("{location}: {error}"),
        )
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::schema::{self};

    fn descriptor() -> CapabilityDescriptor {
        CapabilityDescriptor {
            id: "test.scale".into(),
            version: "1".into(),
            description: "Scale a host object".into(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["target", "factor"],
                "properties": {
                    "target": ResourceRef::schema("Cloud"),
                    "factor": {"type": "number", "exclusiveMinimum": 0}
                }
            }),
            ..CapabilityDescriptor::default()
        }
    }

    #[test]
    fn registers_descriptors_and_rejects_duplicates_and_bad_identity() {
        let mut catalogue = Catalogue::new();
        catalogue.register(descriptor()).unwrap();
        assert_eq!(
            catalogue.register(descriptor()).unwrap_err().kind,
            CapabilityErrorKind::Duplicate
        );
        for id in ["scale", "test.", "test.sc-ale", ".scale"] {
            let mut invalid = descriptor();
            invalid.id = id.into();
            assert_eq!(
                Catalogue::new().register(invalid).unwrap_err().kind,
                CapabilityErrorKind::InvalidDescriptor,
                "{id}"
            );
        }
        let mut not_object = descriptor();
        not_object.input_schema = json!({"type": "string"});
        assert_eq!(
            Catalogue::new().register(not_object).unwrap_err().kind,
            CapabilityErrorKind::InvalidDescriptor
        );
    }

    #[test]
    fn schemas_use_2020_12_without_external_references() {
        let mut draft7 = descriptor();
        draft7.input_schema["$schema"] = json!("http://json-schema.org/draft-07/schema#");
        assert_eq!(
            Catalogue::new().register(draft7).unwrap_err(),
            CapabilityError::new(
                CapabilityErrorKind::InvalidDescriptor,
                "schemas must use JSON Schema 2020-12"
            )
        );
        let mut explicit = descriptor();
        explicit.input_schema["$schema"] = json!(SCHEMA_DIALECT);
        Catalogue::new().register(explicit).unwrap();
        let mut remote = descriptor();
        remote.input_schema = json!({
            "type": "object",
            "properties": {"x": {"$ref": "https://example.com/schema.json"}}
        });
        let error = Catalogue::new().register(remote).unwrap_err();
        assert_eq!(error.kind, CapabilityErrorKind::InvalidDescriptor);
        assert!(
            error.message.contains("https://example.com/schema.json"),
            "{}",
            error.message
        );
    }

    #[test]
    fn validates_inputs_and_versions() {
        let mut catalogue = Catalogue::new();
        catalogue.register(descriptor()).unwrap();
        let target = json!({"kind": "Cloud", "id": "cloud_1", "scope": "project"});
        assert!(
            catalogue
                .validate_input("test.scale", "1", &json!({"target": target, "factor": 2}))
                .is_ok()
        );
        let error = catalogue
            .validate_input("test.scale", "1", &json!({"target": target, "factor": 0}))
            .unwrap_err();
        assert_eq!(error.kind, CapabilityErrorKind::InvalidInput);
        assert!(error.message.starts_with("/factor"), "{}", error.message);
        let wrong_kind = json!({"target": {"kind": "Mesh", "id": "m"}, "factor": 1});
        assert!(
            catalogue
                .validate_input("test.scale", "1", &wrong_kind)
                .is_err()
        );
        assert_eq!(
            catalogue
                .validate_input("test.scale", "2", &json!({}))
                .unwrap_err()
                .kind,
            CapabilityErrorKind::VersionMismatch
        );
        assert_eq!(
            catalogue
                .validate_input("test.other", "1", &json!({}))
                .unwrap_err()
                .kind,
            CapabilityErrorKind::NotFound
        );
    }

    #[test]
    fn descriptors_require_explicit_metadata() {
        let value = json!({
            "id": "test.scale",
            "version": "1",
            "description": "Scale a host object",
            "input_schema": {"type": "object"},
        });
        assert!(serde_json::from_value::<CapabilityDescriptor>(value.clone()).is_err());
        let mut complete = value;
        complete["supports_cancellation"] = json!(true);
        complete["supports_progress"] = json!(false);
        let descriptor: CapabilityDescriptor = serde_json::from_value(complete).unwrap();
        assert!(descriptor.supports_cancellation);
        assert!(!descriptor.supports_progress);
    }

    #[test]
    fn resource_references_serialize_without_empty_scope() {
        let reference = ResourceRef {
            kind: "Cloud".into(),
            id: "cloud_1".into(),
            scope: None,
        };
        assert_eq!(
            serde_json::to_value(&reference).unwrap(),
            json!({"kind": "Cloud", "id": "cloud_1"})
        );
    }

    #[test]
    fn a_typed_reference_has_the_same_shape_as_the_hand_written_schema() {
        let derived = schema::schema_for::<ResourceRef>().unwrap();
        let mut by_hand = ResourceRef::schema("Cloud");
        by_hand["properties"]["kind"] = derived["properties"]["kind"].clone();

        assert_eq!(derived["required"], by_hand["required"]);
        assert_eq!(derived["additionalProperties"], false);
        for field in ["kind", "id", "scope"] {
            let (derived, by_hand) = (&derived["properties"][field], &by_hand["properties"][field]);
            assert_eq!(derived["type"], by_hand["type"], "{field}");
            assert_eq!(derived["minLength"], by_hand["minLength"], "{field}");
            assert!(derived.get("maxLength").is_none(), "{field}");
            assert!(by_hand.get("maxLength").is_none(), "{field}");
        }
    }

    #[test]
    fn resource_references_have_no_length_cap() {
        let mut catalogue = Catalogue::new();
        catalogue.register(descriptor()).unwrap();
        let input = json!({
            "target": {"kind": "Cloud", "id": "x".repeat(4096)},
            "factor": 2
        });
        assert!(catalogue.validate_input("test.scale", "1", &input).is_ok());
    }
}
