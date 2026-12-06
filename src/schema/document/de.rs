//! Document binary deserialization API
//!
//! The deserialization API is strongly inspired by serde's API but with
//! some tweaks, mostly around some of the types being concrete (errors)
//! and some more specific types being visited (Ips, datetime, etc...)
//!
//! The motivation behind this API is to provide a easy to implement and
//! efficient way of deserializing a potentially arbitrarily nested object.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Display;
use std::io;
use std::io::{BufRead, Read};
use std::marker::PhantomData;
use std::net::Ipv6Addr;
use std::sync::Arc;

use columnar::MonotonicallyMappableToU128;
use common::{u64_to_f64, BinarySerializable, DateTime, VInt};

use super::se::{BinaryObjectSerializer, BinaryValueSerializer};
use super::{OwnedValue, Value};
use crate::schema::document::type_codes;
use crate::schema::{Facet, Field};
use crate::store::{DocStoreVersion, DOC_STORE_VERSION};
use crate::tokenizer::PreTokenizedString;

#[derive(Debug, thiserror::Error, Clone)]
/// An error which occurs while attempting to deserialize a given value
/// by using the provided value visitor.
pub enum DeserializeError {
    #[error("Unsupported Type: {0:?} cannot be deserialized from the given visitor")]
    /// The value cannot be deserialized from the given type.
    UnsupportedType(ValueType),
    #[error("Type Mismatch: Expected {expected:?} but found {actual:?}")]
    /// The value cannot be deserialized from the given type.
    TypeMismatch {
        /// The expected value type.
        expected: ValueType,
        /// The actual value type read.
        actual: ValueType,
    },
    #[error("The value could not be read: {0}")]
    /// The value was unable to be read due to the error.
    CorruptedValue(Arc<io::Error>),
    #[error("{0}")]
    /// A custom error message.
    Custom(String),
    #[error("Version {0}, Max version supported: {1}")]
    /// Unsupported version error.
    UnsupportedVersion(u32, u32),
}

impl DeserializeError {
    /// Creates a new custom deserialize error.
    pub fn custom(msg: impl Display) -> Self {
        Self::Custom(msg.to_string())
    }
}

impl From<io::Error> for DeserializeError {
    fn from(error: io::Error) -> Self {
        Self::CorruptedValue(Arc::new(error))
    }
}

/// The core trait for deserializing a document.
///
/// TODO: Improve docs
pub trait DocumentDeserialize: Sized {
    /// Attempts to deserialize Self from a given document deserializer.
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: DocumentDeserializer<'de>;
}

/// A deserializer that can walk through each entry in the document.
pub trait DocumentDeserializer<'de> {
    /// A indicator as to how many values are in the document.
    ///
    /// This can be used to pre-allocate entries but should not
    /// be depended on as a fixed size.
    fn size_hint(&self) -> usize;

    /// Attempts to deserialize the next field in the document.
    fn next_field<V: ValueDeserialize>(&mut self) -> Result<Option<(Field, V)>, DeserializeError>;

    /// Attempts to read the next field in the document, deserializing its value as `V` when
    /// `keep` returns true for the field and skipping the value otherwise.
    ///
    /// Returns `Ok(None)` once every field has been read, and `Some((field, None))` for a
    /// field whose value was skipped. This lets a caller that wants only some fields avoid
    /// materializing the others: the binary document deserializer steps over a skipped value
    /// without decoding it (see [`ValueDeserializer::skip`]).
    ///
    /// The provided implementation is correct for any deserializer but decodes every value:
    /// it reads the value as an [`OwnedValue`] and, for a kept field, re-reads it as `V`.
    /// Deserializers that can tell a field apart from its value should override it.
    fn next_field_or_skip<V, F>(
        &mut self,
        keep: F,
    ) -> Result<Option<(Field, Option<V>)>, DeserializeError>
    where
        V: ValueDeserialize,
        F: FnOnce(Field) -> bool,
    {
        let Some((field, value)) = self.next_field::<OwnedValue>()? else {
            return Ok(None);
        };
        if !keep(field) {
            return Ok(Some((field, None)));
        }
        let mut bytes = Vec::new();
        BinaryValueSerializer::new(&mut bytes).serialize_value((&value).as_value())?;
        let mut reader: &[u8] = &bytes;
        let deserializer = BinaryValueDeserializer::from_reader(&mut reader, DOC_STORE_VERSION)?;
        Ok(Some((field, Some(V::deserialize(deserializer)?))))
    }
}

/// The core trait for deserializing values.
///
/// TODO: Improve docs
pub trait ValueDeserialize: Sized {
    /// Attempts to deserialize Self from a given value deserializer.
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de>;
}

/// A value deserializer.
pub trait ValueDeserializer<'de> {
    /// Attempts to deserialize a null value from the deserializer.
    fn deserialize_null(self) -> Result<(), DeserializeError>;

    /// Attempts to deserialize a string value from the deserializer.
    fn deserialize_string(self) -> Result<String, DeserializeError>;

    /// Attempts to deserialize a u64 value from the deserializer.
    fn deserialize_u64(self) -> Result<u64, DeserializeError>;

    /// Attempts to deserialize an i64 value from the deserializer.
    fn deserialize_i64(self) -> Result<i64, DeserializeError>;

    /// Attempts to deserialize a f64 value from the deserializer.
    fn deserialize_f64(self) -> Result<f64, DeserializeError>;

    /// Attempts to deserialize a datetime value from the deserializer.
    fn deserialize_datetime(self) -> Result<DateTime, DeserializeError>;

    /// Attempts to deserialize a facet value from the deserializer.
    fn deserialize_facet(self) -> Result<Facet, DeserializeError>;

    /// Attempts to deserialize a bytes value from the deserializer.
    fn deserialize_bytes(self) -> Result<Vec<u8>, DeserializeError>;

    /// Attempts to deserialize an IP address value from the deserializer.
    fn deserialize_ip_address(self) -> Result<Ipv6Addr, DeserializeError>;

    /// Attempts to deserialize a bool value from the deserializer.
    fn deserialize_bool(self) -> Result<bool, DeserializeError>;

    /// Attempts to deserialize a pre-tokenized string value from the deserializer.
    fn deserialize_pre_tokenized_string(self) -> Result<PreTokenizedString, DeserializeError>;

    /// Attempts to deserialize the value using a given visitor.
    fn deserialize_any<V>(self, visitor: V) -> Result<V::Value, DeserializeError>
    where V: ValueVisitor;

    /// Consumes the value without producing it.
    ///
    /// The provided implementation deserializes the value and drops it. A deserializer that
    /// can step over a value's encoding should override it so that skipping a value does not
    /// allocate in proportion to it.
    fn skip(self) -> Result<(), DeserializeError>
    where Self: Sized {
        self.deserialize_any(IgnoredValueVisitor)
    }
}

/// A value that is skipped rather than deserialized, like serde's `IgnoredAny`.
///
/// Deserializing it calls [`ValueDeserializer::skip`], so it can stand for an array element,
/// an object member or a document field whose value is not needed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IgnoredValue;

impl ValueDeserialize for IgnoredValue {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.skip()?;
        Ok(IgnoredValue)
    }
}

/// Accepts and drops any value: the provided [`ValueDeserializer::skip`].
struct IgnoredValueVisitor;

impl ValueVisitor for IgnoredValueVisitor {
    type Value = ();

    fn visit_null(&self) -> Result<(), DeserializeError> {
        Ok(())
    }
    fn visit_str(&self, _val: &str) -> Result<(), DeserializeError> {
        Ok(())
    }
    fn visit_string(&self, _val: String) -> Result<(), DeserializeError> {
        Ok(())
    }
    fn visit_u64(&self, _val: u64) -> Result<(), DeserializeError> {
        Ok(())
    }
    fn visit_i64(&self, _val: i64) -> Result<(), DeserializeError> {
        Ok(())
    }
    fn visit_f64(&self, _val: f64) -> Result<(), DeserializeError> {
        Ok(())
    }
    fn visit_bool(&self, _val: bool) -> Result<(), DeserializeError> {
        Ok(())
    }
    fn visit_datetime(&self, _val: DateTime) -> Result<(), DeserializeError> {
        Ok(())
    }
    fn visit_ip_address(&self, _val: Ipv6Addr) -> Result<(), DeserializeError> {
        Ok(())
    }
    fn visit_facet(&self, _val: Facet) -> Result<(), DeserializeError> {
        Ok(())
    }
    fn visit_bytes(&self, _val: Vec<u8>) -> Result<(), DeserializeError> {
        Ok(())
    }
    fn visit_pre_tokenized_string(&self, _val: PreTokenizedString) -> Result<(), DeserializeError> {
        Ok(())
    }
    fn visit_array<'de, A>(&self, mut access: A) -> Result<(), DeserializeError>
    where A: ArrayAccess<'de> {
        while access.next_element::<IgnoredValue>()?.is_some() {}
        Ok(())
    }
    fn visit_object<'de, A>(&self, mut access: A) -> Result<(), DeserializeError>
    where A: ObjectAccess<'de> {
        while access.next_entry::<IgnoredValue>()?.is_some() {}
        Ok(())
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
/// The type of the value attempting to be deserialized.
pub enum ValueType {
    /// A null value.
    Null,
    /// A string value.
    String,
    /// A u64 value.
    U64,
    /// A i64 value.
    I64,
    /// A f64 value.
    F64,
    /// A datetime value.
    DateTime,
    /// A facet value.
    Facet,
    /// A bytes value.
    Bytes,
    /// A IP address value.
    IpAddr,
    /// A boolean value.
    Bool,
    /// A pre-tokenized string value.
    PreTokStr,
    /// An array of value.
    Array,
    /// A dynamic object value.
    Object,
    /// A JSON object value. Deprecated.
    #[deprecated(note = "We keep this for backwards compatibility, use Object instead")]
    JSONObject,
}

/// A value visitor for deserializing a document value.
///
/// This is strongly inspired by serde but has a few extra types.
///
/// TODO: Improve docs
pub trait ValueVisitor {
    /// The value produced by the visitor.
    type Value;

    #[inline]
    /// Called when the deserializer visits a string value.
    fn visit_null(&self) -> Result<Self::Value, DeserializeError> {
        Err(DeserializeError::UnsupportedType(ValueType::Null))
    }

    #[inline]
    /// Called when the deserializer visits a string value it can lend rather than hand over.
    ///
    /// The string is only borrowed for the duration of the call. The provided implementation
    /// passes an owned copy to [`ValueVisitor::visit_string`], so a visitor that implements only
    /// `visit_string` sees every string; a visitor that can work from a borrowed string
    /// implements this method to avoid allocating one.
    fn visit_str(&self, val: &str) -> Result<Self::Value, DeserializeError> {
        self.visit_string(val.to_owned())
    }

    #[inline]
    /// Called when the deserializer visits a string value.
    fn visit_string(&self, _val: String) -> Result<Self::Value, DeserializeError> {
        Err(DeserializeError::UnsupportedType(ValueType::String))
    }

    #[inline]
    /// Called when the deserializer visits a u64 value.
    fn visit_u64(&self, _val: u64) -> Result<Self::Value, DeserializeError> {
        Err(DeserializeError::UnsupportedType(ValueType::U64))
    }

    #[inline]
    /// Called when the deserializer visits a i64 value.
    fn visit_i64(&self, _val: i64) -> Result<Self::Value, DeserializeError> {
        Err(DeserializeError::UnsupportedType(ValueType::I64))
    }

    #[inline]
    /// Called when the deserializer visits a f64 value.
    fn visit_f64(&self, _val: f64) -> Result<Self::Value, DeserializeError> {
        Err(DeserializeError::UnsupportedType(ValueType::F64))
    }

    #[inline]
    /// Called when the deserializer visits a bool value.
    fn visit_bool(&self, _val: bool) -> Result<Self::Value, DeserializeError> {
        Err(DeserializeError::UnsupportedType(ValueType::Bool))
    }

    #[inline]
    /// Called when the deserializer visits a datetime value.
    fn visit_datetime(&self, _val: DateTime) -> Result<Self::Value, DeserializeError> {
        Err(DeserializeError::UnsupportedType(ValueType::DateTime))
    }

    #[inline]
    /// Called when the deserializer visits an IP address value.
    fn visit_ip_address(&self, _val: Ipv6Addr) -> Result<Self::Value, DeserializeError> {
        Err(DeserializeError::UnsupportedType(ValueType::IpAddr))
    }

    #[inline]
    /// Called when the deserializer visits a facet value.
    fn visit_facet(&self, _val: Facet) -> Result<Self::Value, DeserializeError> {
        Err(DeserializeError::UnsupportedType(ValueType::Facet))
    }

    #[inline]
    /// Called when the deserializer visits a bytes value.
    fn visit_bytes(&self, _val: Vec<u8>) -> Result<Self::Value, DeserializeError> {
        Err(DeserializeError::UnsupportedType(ValueType::Bytes))
    }

    #[inline]
    /// Called when the deserializer visits a pre-tokenized string value.
    fn visit_pre_tokenized_string(
        &self,
        _val: PreTokenizedString,
    ) -> Result<Self::Value, DeserializeError> {
        Err(DeserializeError::UnsupportedType(ValueType::PreTokStr))
    }

    #[inline]
    /// Called when the deserializer visits an array.
    fn visit_array<'de, A>(&self, _access: A) -> Result<Self::Value, DeserializeError>
    where A: ArrayAccess<'de> {
        Err(DeserializeError::UnsupportedType(ValueType::Array))
    }

    #[inline]
    /// Called when the deserializer visits a object value.
    fn visit_object<'de, A>(&self, _access: A) -> Result<Self::Value, DeserializeError>
    where A: ObjectAccess<'de> {
        Err(DeserializeError::UnsupportedType(ValueType::Object))
    }
}

/// Access to a sequence of values which can be deserialized.
pub trait ArrayAccess<'de> {
    /// A indicator as to how many values are in the object.
    ///
    /// This can be used to pre-allocate entries but should not
    /// be depended on as a fixed size.
    fn size_hint(&self) -> usize;

    /// Attempts to deserialize the next element in the sequence.
    fn next_element<V: ValueDeserialize>(&mut self) -> Result<Option<V>, DeserializeError>;
}

/// TODO: Improve docs
pub trait ObjectAccess<'de> {
    /// A indicator as to how many values are in the object.
    ///
    /// This can be used to pre-allocate entries but should not
    /// be depended on as a fixed size.
    fn size_hint(&self) -> usize;

    /// Attempts to deserialize the next key-value pair in the object.
    fn next_entry<V: ValueDeserialize>(&mut self) -> Result<Option<(String, V)>, DeserializeError>;
}

/// The document deserializer used to read the tantivy documents serialized with
/// `BinarySerializable`.
///
/// This acts very similarly to serde's deserialize types and can incrementally
/// deserialize each field of the document from the provided reader (`R`).
///
/// TODO: Switch to slice instead?
pub struct BinaryDocumentDeserializer<'de, R> {
    length: usize,
    position: usize,
    doc_store_version: DocStoreVersion,
    reader: &'de mut R,
}

impl<'de, R> BinaryDocumentDeserializer<'de, R>
where R: BufRead
{
    /// Attempts to create a new document deserializer from a given reader.
    pub(crate) fn from_reader(
        reader: &'de mut R,
        doc_store_version: DocStoreVersion,
    ) -> Result<Self, DeserializeError> {
        let length = VInt::deserialize(reader)?;

        Ok(Self {
            length: length.val() as usize,
            position: 0,
            doc_store_version,
            reader,
        })
    }

    /// Returns true if the deserializer has deserialized all the entries
    /// within the document.
    fn is_complete(&self) -> bool {
        self.position >= self.length
    }
}

impl<'de, R> DocumentDeserializer<'de> for BinaryDocumentDeserializer<'de, R>
where R: BufRead
{
    #[inline]
    fn size_hint(&self) -> usize {
        self.length
    }

    fn next_field<V: ValueDeserialize>(&mut self) -> Result<Option<(Field, V)>, DeserializeError> {
        if self.is_complete() {
            return Ok(None);
        }

        let field = Field::deserialize(self.reader).map_err(DeserializeError::from)?;
        let deserializer =
            BinaryValueDeserializer::from_reader(self.reader, self.doc_store_version)?;
        let value = V::deserialize(deserializer)?;

        self.position += 1;

        Ok(Some((field, value)))
    }

    fn next_field_or_skip<V, F>(
        &mut self,
        keep: F,
    ) -> Result<Option<(Field, Option<V>)>, DeserializeError>
    where
        V: ValueDeserialize,
        F: FnOnce(Field) -> bool,
    {
        if self.is_complete() {
            return Ok(None);
        }

        let field = Field::deserialize(self.reader).map_err(DeserializeError::from)?;
        let deserializer =
            BinaryValueDeserializer::from_reader(self.reader, self.doc_store_version)?;
        let value = if keep(field) {
            Some(V::deserialize(deserializer)?)
        } else {
            deserializer.skip()?;
            None
        };

        self.position += 1;

        Ok(Some((field, value)))
    }
}

/// Advances `reader` past `len` bytes without copying them out.
fn skip_bytes<R: BufRead>(reader: &mut R, mut len: u64) -> io::Result<()> {
    while len > 0 {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "failed to skip a value: the data ends inside it",
            ));
        }
        let step = len.min(available.len() as u64) as usize;
        reader.consume(step);
        len -= step as u64;
    }
    Ok(())
}

/// A single value deserializer that deserializes a value serialized with `BinarySerializable`.
/// TODO: Improve docs
pub struct BinaryValueDeserializer<'de, R> {
    value_type: ValueType,
    reader: &'de mut R,
    doc_store_version: DocStoreVersion,
}

impl<'de, R> BinaryValueDeserializer<'de, R>
where R: BufRead
{
    /// Attempts to create a new value deserializer from a given reader.
    fn from_reader(
        reader: &'de mut R,
        doc_store_version: DocStoreVersion,
    ) -> Result<Self, DeserializeError> {
        let type_code = <u8 as BinarySerializable>::deserialize(reader)?;

        let value_type = match type_code {
            type_codes::TEXT_CODE => ValueType::String,
            type_codes::U64_CODE => ValueType::U64,
            type_codes::I64_CODE => ValueType::I64,
            type_codes::F64_CODE => ValueType::F64,
            type_codes::BOOL_CODE => ValueType::Bool,
            type_codes::DATE_CODE => ValueType::DateTime,
            type_codes::HIERARCHICAL_FACET_CODE => ValueType::Facet,
            type_codes::BYTES_CODE => ValueType::Bytes,
            type_codes::EXT_CODE => {
                let ext_type_code = <u8 as BinarySerializable>::deserialize(reader)?;

                match ext_type_code {
                    type_codes::TOK_STR_EXT_CODE => ValueType::PreTokStr,
                    _ => {
                        return Err(DeserializeError::from(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "No extended field type is associated with code {ext_type_code:?}"
                            ),
                        )))
                    }
                }
            }
            type_codes::IP_CODE => ValueType::IpAddr,
            type_codes::NULL_CODE => ValueType::Null,
            type_codes::ARRAY_CODE => ValueType::Array,
            type_codes::OBJECT_CODE => ValueType::Object,
            #[expect(deprecated)]
            type_codes::JSON_OBJ_CODE => ValueType::JSONObject,
            _ => {
                return Err(DeserializeError::from(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("No field type is associated with code {type_code:?}"),
                )))
            }
        };

        Ok(Self {
            value_type,
            reader,
            doc_store_version,
        })
    }

    fn validate_type(&self, expected_type: ValueType) -> Result<(), DeserializeError> {
        if self.value_type == expected_type {
            Ok(())
        } else {
            Err(DeserializeError::TypeMismatch {
                expected: expected_type,
                actual: self.value_type,
            })
        }
    }
}

impl<'de, R> ValueDeserializer<'de> for BinaryValueDeserializer<'de, R>
where R: BufRead
{
    fn deserialize_null(self) -> Result<(), DeserializeError> {
        self.validate_type(ValueType::Null)?;
        Ok(())
    }

    fn deserialize_string(self) -> Result<String, DeserializeError> {
        self.validate_type(ValueType::String)?;
        <String as BinarySerializable>::deserialize(self.reader).map_err(DeserializeError::from)
    }

    fn deserialize_u64(self) -> Result<u64, DeserializeError> {
        self.validate_type(ValueType::U64)?;
        <u64 as BinarySerializable>::deserialize(self.reader).map_err(DeserializeError::from)
    }

    fn deserialize_i64(self) -> Result<i64, DeserializeError> {
        self.validate_type(ValueType::I64)?;
        <i64 as BinarySerializable>::deserialize(self.reader).map_err(DeserializeError::from)
    }

    fn deserialize_f64(self) -> Result<f64, DeserializeError> {
        self.validate_type(ValueType::F64)?;
        <u64 as BinarySerializable>::deserialize(self.reader)
            .map(u64_to_f64)
            .map_err(DeserializeError::from)
    }

    fn deserialize_datetime(self) -> Result<DateTime, DeserializeError> {
        self.validate_type(ValueType::DateTime)?;
        match self.doc_store_version {
            DocStoreVersion::V1 => {
                let timestamp_micros = <i64 as BinarySerializable>::deserialize(self.reader)?;
                Ok(DateTime::from_timestamp_micros(timestamp_micros))
            }
            DocStoreVersion::V2 => {
                let timestamp_nanos = <i64 as BinarySerializable>::deserialize(self.reader)?;
                Ok(DateTime::from_timestamp_nanos(timestamp_nanos))
            }
        }
    }

    fn deserialize_facet(self) -> Result<Facet, DeserializeError> {
        self.validate_type(ValueType::Facet)?;
        <Facet as BinarySerializable>::deserialize(self.reader).map_err(DeserializeError::from)
    }

    fn deserialize_bytes(self) -> Result<Vec<u8>, DeserializeError> {
        self.validate_type(ValueType::Bytes)?;
        <Vec<u8> as BinarySerializable>::deserialize(self.reader).map_err(DeserializeError::from)
    }

    fn deserialize_ip_address(self) -> Result<Ipv6Addr, DeserializeError> {
        self.validate_type(ValueType::IpAddr)?;
        <u128 as BinarySerializable>::deserialize(self.reader)
            .map(Ipv6Addr::from_u128)
            .map_err(DeserializeError::from)
    }

    fn deserialize_bool(self) -> Result<bool, DeserializeError> {
        self.validate_type(ValueType::Bool)?;
        <bool as BinarySerializable>::deserialize(self.reader).map_err(DeserializeError::from)
    }

    fn deserialize_pre_tokenized_string(self) -> Result<PreTokenizedString, DeserializeError> {
        self.validate_type(ValueType::PreTokStr)?;
        <PreTokenizedString as BinarySerializable>::deserialize(self.reader)
            .map_err(DeserializeError::from)
    }

    fn deserialize_any<V>(self, visitor: V) -> Result<V::Value, DeserializeError>
    where V: ValueVisitor {
        match self.value_type {
            ValueType::Null => visitor.visit_null(),
            ValueType::String => {
                let len = <VInt as BinarySerializable>::deserialize(self.reader)?.val();
                let available = self.reader.fill_buf()?;
                if available.len() as u64 >= len {
                    // The reader holds the whole string: lend it to the visitor.
                    let len = len as usize;
                    let val = std::str::from_utf8(&available[..len])
                        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
                    let result = visitor.visit_str(val);
                    self.reader.consume(len);
                    result
                } else {
                    // The reader cannot lend the string in one piece: read it as
                    // `<String as BinarySerializable>` does.
                    let mut val = String::with_capacity(len as usize);
                    self.reader.take(len).read_to_string(&mut val)?;
                    visitor.visit_string(val)
                }
            }
            ValueType::U64 => {
                let val = self.deserialize_u64()?;
                visitor.visit_u64(val)
            }
            ValueType::I64 => {
                let val = self.deserialize_i64()?;
                visitor.visit_i64(val)
            }
            ValueType::F64 => {
                let val = self.deserialize_f64()?;
                visitor.visit_f64(val)
            }
            ValueType::DateTime => {
                let val = self.deserialize_datetime()?;
                visitor.visit_datetime(val)
            }
            ValueType::Facet => {
                let val = self.deserialize_facet()?;
                visitor.visit_facet(val)
            }
            ValueType::Bytes => {
                let val = self.deserialize_bytes()?;
                visitor.visit_bytes(val)
            }
            ValueType::IpAddr => {
                let val = self.deserialize_ip_address()?;
                visitor.visit_ip_address(val)
            }
            ValueType::Bool => {
                let val = self.deserialize_bool()?;
                visitor.visit_bool(val)
            }
            ValueType::PreTokStr => {
                let val = self.deserialize_pre_tokenized_string()?;
                visitor.visit_pre_tokenized_string(val)
            }
            ValueType::Array => {
                let access =
                    BinaryArrayDeserializer::from_reader(self.reader, self.doc_store_version)?;
                visitor.visit_array(access)
            }
            ValueType::Object => {
                let access =
                    BinaryObjectDeserializer::from_reader(self.reader, self.doc_store_version)?;
                visitor.visit_object(access)
            }
            #[allow(deprecated)]
            ValueType::JSONObject => {
                // This is a compatibility layer
                // The implementation is slow, but is temporary anyways
                let mut de = serde_json::Deserializer::from_reader(self.reader);
                let json_map = <serde_json::Map::<String, serde_json::Value> as serde::Deserialize>::deserialize(&mut de).map_err(|err| DeserializeError::Custom(err.to_string()))?;
                let mut out = Vec::new();
                let mut serializer = BinaryObjectSerializer::begin(json_map.len(), &mut out)?;
                for (key, val) in json_map {
                    let val: OwnedValue = val.into();
                    serializer.serialize_entry(&key, (&val).as_value())?;
                }
                serializer.end()?;

                let out_rc = std::rc::Rc::new(out);
                let mut slice: &[u8] = &out_rc;
                let access =
                    BinaryObjectDeserializer::from_reader(&mut slice, self.doc_store_version)?;

                visitor.visit_object(access)
            }
        }
    }

    /// Steps over the value's encoding without decoding it.
    ///
    /// Strings, facets, bytes and pre-tokenized strings are skipped by their length prefix,
    /// and arrays and objects element by element, so nothing is allocated for the value. A
    /// skipped value is checked only for its framing: the bytes of a skipped string are not
    /// checked to be UTF-8, nor those of a pre-tokenized string to be valid JSON.
    ///
    /// A legacy (doc store version 1) JSON object value is stored as JSON text without a length
    /// prefix, so its end is found by scanning the text; its strings, numbers and keys are not
    /// decoded. The scan keeps one byte per level of nesting.
    fn skip(self) -> Result<(), DeserializeError> {
        match self.value_type {
            ValueType::Null => Ok(()),
            ValueType::String | ValueType::Facet | ValueType::Bytes | ValueType::PreTokStr => {
                let len = <VInt as BinarySerializable>::deserialize(self.reader)?.val();
                skip_bytes(self.reader, len).map_err(DeserializeError::from)
            }
            ValueType::U64 => self.deserialize_u64().map(drop),
            ValueType::I64 => self.deserialize_i64().map(drop),
            ValueType::F64 => self.deserialize_f64().map(drop),
            ValueType::DateTime => self.deserialize_datetime().map(drop),
            ValueType::IpAddr => self.deserialize_ip_address().map(drop),
            ValueType::Bool => self.deserialize_bool().map(drop),
            // An object is stored as an array of `[key, value, key, value, ...]`.
            ValueType::Array | ValueType::Object => {
                let len = <VInt as BinarySerializable>::deserialize(self.reader)?.val();
                for _ in 0..len {
                    BinaryValueDeserializer::from_reader(self.reader, self.doc_store_version)?
                        .skip()?;
                }
                Ok(())
            }
            #[allow(deprecated)]
            ValueType::JSONObject => {
                let mut de = serde_json::Deserializer::from_reader(self.reader);
                <serde::de::IgnoredAny as serde::Deserialize>::deserialize(&mut de)
                    .map_err(|err| DeserializeError::Custom(err.to_string()))?;
                Ok(())
            }
        }
    }
}

/// A deserializer for an array of values serialized with `BinarySerializable`.
/// TODO: Improve docs
pub struct BinaryArrayDeserializer<'de, R> {
    length: usize,
    position: usize,
    reader: &'de mut R,
    doc_store_version: DocStoreVersion,
}

impl<'de, R> BinaryArrayDeserializer<'de, R>
where R: BufRead
{
    /// Attempts to create a new array deserializer from a given reader.
    fn from_reader(
        reader: &'de mut R,
        doc_store_version: DocStoreVersion,
    ) -> Result<Self, DeserializeError> {
        let length = <VInt as BinarySerializable>::deserialize(reader)?;

        Ok(Self {
            length: length.val() as usize,
            position: 0,
            reader,
            doc_store_version,
        })
    }

    /// Returns true if the deserializer has deserialized all the elements
    /// within the array.
    fn is_complete(&self) -> bool {
        self.position >= self.length
    }
}

impl<'de, R> ArrayAccess<'de> for BinaryArrayDeserializer<'de, R>
where R: BufRead
{
    #[inline]
    fn size_hint(&self) -> usize {
        self.length
    }

    fn next_element<V: ValueDeserialize>(&mut self) -> Result<Option<V>, DeserializeError> {
        if self.is_complete() {
            return Ok(None);
        }

        let deserializer =
            BinaryValueDeserializer::from_reader(self.reader, self.doc_store_version)?;
        let value = V::deserialize(deserializer)?;

        // Advance the position cursor.
        self.position += 1;

        Ok(Some(value))
    }
}

/// A deserializer for a object consisting of key-value pairs.
pub struct BinaryObjectDeserializer<'de, R> {
    /// The inner deserializer.
    ///
    /// Internally an object is just represented by an array
    /// in the format of `[key, value, key, value, key, value]`.
    inner: BinaryArrayDeserializer<'de, R>,
}

impl<'de, R> BinaryObjectDeserializer<'de, R>
where R: BufRead
{
    /// Attempts to create a new object deserializer from a given reader.
    fn from_reader(
        reader: &'de mut R,
        doc_store_version: DocStoreVersion,
    ) -> Result<Self, DeserializeError> {
        let inner = BinaryArrayDeserializer::from_reader(reader, doc_store_version)?;
        Ok(Self { inner })
    }
}

impl<'de, R> ObjectAccess<'de> for BinaryObjectDeserializer<'de, R>
where R: BufRead
{
    #[inline]
    /// A indicator as to how many values are in the object.
    ///
    /// This can be used to pre-allocate entries but should not
    /// be depended on as a fixed size.
    fn size_hint(&self) -> usize {
        // We divide by 2 here as we know our elements are going to be
        // in the format of `[key, value, key, value, key, value]`.
        self.inner.size_hint() / 2
    }

    /// Attempts to deserialize the next key-value pair in the object.
    fn next_entry<V: ValueDeserialize>(&mut self) -> Result<Option<(String, V)>, DeserializeError> {
        if self.inner.is_complete() {
            return Ok(None);
        }

        let key = self.inner.next_element::<String>()?.expect(
            "Deserializer should not be empty as it is not marked as complete, this is a bug",
        );
        let value = self.inner.next_element::<V>()?.expect(
            "Deserializer should not be empty as it is not marked as complete, this is a bug",
        );

        Ok(Some((key, value)))
    }
}

// Core type implementations

impl ValueDeserialize for String {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.deserialize_string()
    }
}

impl ValueDeserialize for u64 {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.deserialize_u64()
    }
}

impl ValueDeserialize for i64 {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.deserialize_i64()
    }
}

impl ValueDeserialize for f64 {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.deserialize_f64()
    }
}

impl ValueDeserialize for DateTime {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.deserialize_datetime()
    }
}

impl ValueDeserialize for Ipv6Addr {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.deserialize_ip_address()
    }
}

impl ValueDeserialize for Facet {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.deserialize_facet()
    }
}

impl ValueDeserialize for Vec<u8> {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.deserialize_bytes()
    }
}

impl ValueDeserialize for PreTokenizedString {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.deserialize_pre_tokenized_string()
    }
}

// Collections kind of suck, but can't think of a nicer way of doing this generically
// without quite literally cloning serde entirely...

struct VecVisitor<T: ValueDeserialize>(PhantomData<T>);
impl<T: ValueDeserialize> ValueVisitor for VecVisitor<T> {
    type Value = Vec<T>;

    fn visit_array<'de, A>(&self, mut access: A) -> Result<Self::Value, DeserializeError>
    where A: ArrayAccess<'de> {
        let mut entries = Vec::with_capacity(access.size_hint());
        while let Some(value) = access.next_element()? {
            entries.push(value);
        }
        Ok(entries)
    }
}
impl<T: ValueDeserialize> ValueDeserialize for Vec<T> {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.deserialize_any(VecVisitor(PhantomData))
    }
}

struct BTreeMapVisitor<T: ValueDeserialize>(PhantomData<T>);
impl<T: ValueDeserialize> ValueVisitor for BTreeMapVisitor<T> {
    type Value = BTreeMap<String, T>;

    fn visit_object<'de, A>(&self, mut access: A) -> Result<Self::Value, DeserializeError>
    where A: ObjectAccess<'de> {
        let mut entries = BTreeMap::new();
        while let Some((key, value)) = access.next_entry()? {
            entries.insert(key, value);
        }
        Ok(entries)
    }
}
impl<T: ValueDeserialize> ValueDeserialize for BTreeMap<String, T> {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.deserialize_any(BTreeMapVisitor(PhantomData))
    }
}

struct HashMapVisitor<T: ValueDeserialize>(PhantomData<T>);
impl<T: ValueDeserialize> ValueVisitor for HashMapVisitor<T> {
    type Value = HashMap<String, T>;

    fn visit_object<'de, A>(&self, mut access: A) -> Result<Self::Value, DeserializeError>
    where A: ObjectAccess<'de> {
        let mut entries = HashMap::with_capacity(access.size_hint());
        while let Some((key, value)) = access.next_entry()? {
            entries.insert(key, value);
        }
        Ok(entries)
    }
}
impl<T: ValueDeserialize> ValueDeserialize for HashMap<String, T> {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.deserialize_any(HashMapVisitor(PhantomData))
    }
}

struct KeyValuesVecVisitor<T: ValueDeserialize>(PhantomData<T>);
impl<T: ValueDeserialize> ValueVisitor for KeyValuesVecVisitor<T> {
    type Value = Vec<(String, T)>;

    fn visit_object<'de, A>(&self, mut access: A) -> Result<Self::Value, DeserializeError>
    where A: ObjectAccess<'de> {
        let mut entries = Vec::with_capacity(access.size_hint());
        while let Some(entry) = access.next_entry()? {
            entries.push(entry);
        }
        Ok(entries)
    }
}
impl<T: ValueDeserialize> ValueDeserialize for Vec<(String, T)> {
    #[inline]
    fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
    where D: ValueDeserializer<'de> {
        deserializer.deserialize_any(KeyValuesVecVisitor(PhantomData))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use serde_json::Number;
    use tokenizer_api::Token;

    use super::*;
    use crate::schema::document::existing_type_impls::JsonObjectIter;
    use crate::schema::document::se::BinaryValueSerializer;
    use crate::schema::document::{ReferenceValue, ReferenceValueLeaf};
    use crate::store::DOC_STORE_VERSION;

    fn serialize_value<'a>(value: ReferenceValue<'a, &'a serde_json::Value>) -> Vec<u8> {
        let mut writer = Vec::new();

        let mut serializer = BinaryValueSerializer::new(&mut writer);
        serializer.serialize_value(value).expect("Serialize value");

        writer
    }

    fn serialize_owned_value<'a>(value: ReferenceValue<'a, &'a OwnedValue>) -> Vec<u8> {
        let mut writer = Vec::new();

        let mut serializer = BinaryValueSerializer::new(&mut writer);
        serializer.serialize_value(value).expect("Serialize value");

        writer
    }

    fn deserialize_value(buffer: Vec<u8>) -> crate::schema::OwnedValue {
        let mut cursor = Cursor::new(buffer);
        let deserializer =
            BinaryValueDeserializer::from_reader(&mut cursor, DOC_STORE_VERSION).unwrap();
        crate::schema::OwnedValue::deserialize(deserializer).expect("Deserialize value")
    }

    #[test]
    fn test_simple_value_serialize() {
        let result = serialize_value(ReferenceValueLeaf::Null.into());
        let value = deserialize_value(result);
        assert_eq!(value, crate::schema::OwnedValue::Null);

        let result = serialize_value(ReferenceValueLeaf::Str("hello, world").into());
        let value = deserialize_value(result);
        assert_eq!(
            value,
            crate::schema::OwnedValue::Str(String::from("hello, world"))
        );

        let result = serialize_value(ReferenceValueLeaf::U64(123).into());
        let value = deserialize_value(result);
        assert_eq!(value, crate::schema::OwnedValue::U64(123));

        let result = serialize_value(ReferenceValueLeaf::I64(-123).into());
        let value = deserialize_value(result);
        assert_eq!(value, crate::schema::OwnedValue::I64(-123));

        let result = serialize_value(ReferenceValueLeaf::F64(123.3845).into());
        let value = deserialize_value(result);
        assert_eq!(value, crate::schema::OwnedValue::F64(123.3845));

        let result = serialize_value(ReferenceValueLeaf::Bool(false).into());
        let value = deserialize_value(result);
        assert_eq!(value, crate::schema::OwnedValue::Bool(false));

        let result =
            serialize_value(ReferenceValueLeaf::Date(DateTime::from_timestamp_micros(100)).into());
        let value = deserialize_value(result);
        assert_eq!(
            value,
            crate::schema::OwnedValue::Date(DateTime::from_timestamp_micros(100))
        );

        let facet = Facet::from_text("/hello/world").unwrap();
        let result = serialize_value(ReferenceValueLeaf::Facet(facet.encoded_str()).into());
        let value = deserialize_value(result);
        assert_eq!(value, crate::schema::OwnedValue::Facet(facet));

        let pre_tok_str = PreTokenizedString {
            text: "hello, world".to_string(),
            tokens: vec![Token::default(), Token::default()],
        };
        let result =
            serialize_value(ReferenceValueLeaf::PreTokStr(pre_tok_str.clone().into()).into());
        let value = deserialize_value(result);
        assert_eq!(value, crate::schema::OwnedValue::PreTokStr(pre_tok_str));
    }

    #[test]
    fn test_array_serialize() {
        let elements = [serde_json::Value::Null, serde_json::Value::Null];
        let result = serialize_value(ReferenceValue::Array(elements.iter()));
        let value = deserialize_value(result);
        assert_eq!(
            value,
            crate::schema::OwnedValue::Array(vec![
                crate::schema::OwnedValue::Null,
                crate::schema::OwnedValue::Null,
            ]),
        );

        let elements = [
            serde_json::Value::String("Hello, world".into()),
            serde_json::Value::String("Some demo".into()),
        ];
        let result = serialize_value(ReferenceValue::Array(elements.iter()));
        let value = deserialize_value(result);
        assert_eq!(
            value,
            crate::schema::OwnedValue::Array(vec![
                crate::schema::OwnedValue::Str(String::from("Hello, world")),
                crate::schema::OwnedValue::Str(String::from("Some demo")),
            ]),
        );

        let elements = [];
        let result = serialize_value(ReferenceValue::Array(elements.iter()));
        let value = deserialize_value(result);
        assert_eq!(value, crate::schema::OwnedValue::Array(vec![]));

        let elements = [
            serde_json::Value::Null,
            serde_json::Value::String("Hello, world".into()),
            serde_json::Value::Number(12345.into()),
        ];
        let result = serialize_value(ReferenceValue::Array(elements.iter()));
        let value = deserialize_value(result);
        assert_eq!(
            value,
            crate::schema::OwnedValue::Array(vec![
                crate::schema::OwnedValue::Null,
                crate::schema::OwnedValue::Str(String::from("Hello, world")),
                crate::schema::OwnedValue::I64(12345),
            ]),
        );
    }

    #[test]
    fn test_object_serialize() {
        let mut object = serde_json::Map::new();
        object.insert(
            "my-first-key".into(),
            serde_json::Value::String("Hello".into()),
        );
        object.insert("my-second-key".into(), serde_json::Value::Null);
        object.insert(
            "my-third-key".into(),
            serde_json::Value::Number(Number::from_f64(123.0).unwrap()),
        );
        let result = serialize_value(ReferenceValue::Object(JsonObjectIter(object.iter())));
        let value = deserialize_value(result);

        let mut expected_object = BTreeMap::new();
        expected_object.insert(
            "my-first-key".to_string(),
            crate::schema::OwnedValue::Str(String::from("Hello")),
        );
        expected_object.insert("my-second-key".to_string(), crate::schema::OwnedValue::Null);
        expected_object.insert(
            "my-third-key".to_string(),
            crate::schema::OwnedValue::F64(123.0),
        );
        assert_eq!(
            value,
            crate::schema::OwnedValue::Object(expected_object.into_iter().collect())
        );

        let object = serde_json::Map::new();
        let result = serialize_value(ReferenceValue::Object(JsonObjectIter(object.iter())));
        let value = deserialize_value(result);
        let expected_object = BTreeMap::new();
        assert_eq!(
            value,
            crate::schema::OwnedValue::Object(expected_object.into_iter().collect())
        );

        let mut object = serde_json::Map::new();
        object.insert("my-first-key".into(), serde_json::Value::Null);
        object.insert("my-second-key".into(), serde_json::Value::Null);
        object.insert("my-third-key".into(), serde_json::Value::Null);
        let result = serialize_value(ReferenceValue::Object(JsonObjectIter(object.iter())));
        let value = deserialize_value(result);
        let mut expected_object = BTreeMap::new();
        expected_object.insert("my-first-key".to_string(), crate::schema::OwnedValue::Null);
        expected_object.insert("my-second-key".to_string(), crate::schema::OwnedValue::Null);
        expected_object.insert("my-third-key".to_string(), crate::schema::OwnedValue::Null);
        assert_eq!(
            value,
            crate::schema::OwnedValue::Object(expected_object.into_iter().collect())
        );
    }

    #[test]
    fn test_json_compat() {
        let data = [
            8, 123, 34, 107, 101, 121, 97, 58, 34, 58, 34, 98, 108, 117, 98, 34, 44, 34, 118, 97,
            108, 115, 34, 58, 123, 34, 104, 101, 121, 34, 58, 34, 104, 111, 34, 125, 125,
        ]
        .to_vec();
        let expected = json!({
            "keya:": "blub",
            "vals": {
                "hey": "ho"
            }
        });
        let expected_val: OwnedValue = expected.clone().into();

        let value = deserialize_value(data);
        assert_eq!(value, expected_val);
    }

    #[test]
    fn test_nested_date_precision() {
        let object = OwnedValue::Object(vec![(
            "my-date".into(),
            OwnedValue::Date(DateTime::from_timestamp_nanos(323456)),
        )]);
        let result = serialize_owned_value((&object).as_value());
        let value = deserialize_value(result);
        assert_eq!(value, object);
    }

    #[test]
    fn test_nested_serialize() {
        let mut object = serde_json::Map::new();
        object.insert(
            "my-array".into(),
            serde_json::Value::Array(vec![
                serde_json::Value::Null,
                serde_json::Value::String(String::from("bobby of the sea")),
            ]),
        );
        object.insert(
            "my-object".into(),
            serde_json::Value::Object(
                vec![
                    (
                        "inner-1".to_string(),
                        serde_json::Value::Number((-123i64).into()),
                    ),
                    (
                        "inner-2".to_string(),
                        serde_json::Value::String(String::from("bobby of the sea 2")),
                    ),
                ]
                .into_iter()
                .collect(),
            ),
        );
        let result = serialize_value(ReferenceValue::Object(JsonObjectIter(object.iter())));
        let value = deserialize_value(result);

        let mut expected_object = BTreeMap::new();
        expected_object.insert(
            "my-array".to_string(),
            crate::schema::OwnedValue::Array(vec![
                crate::schema::OwnedValue::Null,
                crate::schema::OwnedValue::Str(String::from("bobby of the sea")),
            ]),
        );
        expected_object.insert(
            "my-object".to_string(),
            crate::schema::OwnedValue::Object(
                vec![
                    (
                        "inner-1".to_string(),
                        crate::schema::OwnedValue::I64(-123i64),
                    ),
                    (
                        "inner-2".to_string(),
                        crate::schema::OwnedValue::Str(String::from("bobby of the sea 2")),
                    ),
                ]
                .into_iter()
                .collect(),
            ),
        );
        assert_eq!(
            value,
            crate::schema::OwnedValue::Object(expected_object.into_iter().collect())
        );

        // Some more extreme nesting that might behave weirdly
        let mut object = serde_json::Map::new();
        object.insert(
            "my-array".into(),
            serde_json::Value::Array(vec![serde_json::Value::Array(vec![
                serde_json::Value::Array(vec![]),
                serde_json::Value::Array(vec![serde_json::Value::Null]),
            ])]),
        );
        let result = serialize_value(ReferenceValue::Object(JsonObjectIter(object.iter())));
        let value = deserialize_value(result);

        let mut expected_object = BTreeMap::new();
        expected_object.insert(
            "my-array".to_string(),
            OwnedValue::Array(vec![OwnedValue::Array(vec![
                OwnedValue::Array(vec![]),
                OwnedValue::Array(vec![OwnedValue::Null]),
            ])]),
        );
        assert_eq!(
            value,
            OwnedValue::Object(expected_object.into_iter().collect())
        );
    }

    // Skipping a value without decoding it, and borrowed strings.

    fn every_kind_of_value() -> Vec<OwnedValue> {
        let leaves = vec![
            OwnedValue::Null,
            OwnedValue::Str("hello, world".to_string()),
            OwnedValue::U64(123),
            OwnedValue::I64(-123),
            OwnedValue::F64(123.5),
            OwnedValue::Bool(true),
            OwnedValue::Date(DateTime::from_timestamp_nanos(323456)),
            OwnedValue::Facet(Facet::from_text("/hello/world").unwrap()),
            OwnedValue::Bytes(vec![1, 2, 3, 4]),
            OwnedValue::IpAddr(Ipv6Addr::from_u128(42)),
            OwnedValue::PreTokStr(PreTokenizedString {
                text: "hello, world".to_string(),
                tokens: vec![Token::default(), Token::default()],
            }),
        ];
        let mut values = leaves.clone();
        values.push(OwnedValue::Array(vec![]));
        values.push(OwnedValue::Array(leaves.clone()));
        values.push(OwnedValue::Object(vec![]));
        values.push(OwnedValue::Object(vec![
            ("a".to_string(), OwnedValue::Array(leaves.clone())),
            (
                "b".to_string(),
                OwnedValue::Object(vec![(
                    "c".to_string(),
                    OwnedValue::Array(vec![OwnedValue::Array(vec![OwnedValue::Str(
                        "deep".to_string(),
                    )])]),
                )]),
            ),
        ]));
        values
    }

    /// `bytes` followed by a u64 sentinel value.
    fn with_sentinel(mut bytes: Vec<u8>) -> Vec<u8> {
        bytes.extend(serialize_owned_value(
            (&OwnedValue::U64(987_654)).as_value(),
        ));
        bytes
    }

    fn assert_skips_to_sentinel(bytes: Vec<u8>) {
        let bytes = with_sentinel(bytes);
        let mut reader: &[u8] = &bytes;
        let deserializer =
            BinaryValueDeserializer::from_reader(&mut reader, DOC_STORE_VERSION).unwrap();
        deserializer.skip().expect("skip value");
        let deserializer =
            BinaryValueDeserializer::from_reader(&mut reader, DOC_STORE_VERSION).unwrap();
        assert_eq!(deserializer.deserialize_u64().unwrap(), 987_654);
        assert!(reader.is_empty());
    }

    #[test]
    fn test_skip_every_value_type() {
        for value in every_kind_of_value() {
            assert_skips_to_sentinel(serialize_owned_value((&value).as_value()));
        }
    }

    #[test]
    fn test_skip_legacy_json_object() {
        let data = vec![
            8, 123, 34, 107, 101, 121, 97, 58, 34, 58, 34, 98, 108, 117, 98, 34, 44, 34, 118, 97,
            108, 115, 34, 58, 123, 34, 104, 101, 121, 34, 58, 34, 104, 111, 34, 125, 125,
        ];
        assert_skips_to_sentinel(data);
        // Escapes, numbers, literals and nesting in the JSON text.
        #[expect(deprecated)]
        let mut data = vec![type_codes::JSON_OBJ_CODE];
        data.extend_from_slice(
            br#"{"a\"}":[1,-2.5e3,true,false,null,{"b":["x\\",{}]}],"c":"\u00e9}"}"#,
        );
        assert_skips_to_sentinel(data);
    }

    #[test]
    fn test_skip_truncated_value_is_an_error_not_an_allocation() {
        // A string declaring a length far beyond the bytes present: skipping it must fail on
        // the missing bytes rather than reserve the declared length.
        let mut data = vec![type_codes::TEXT_CODE];
        VInt(1 << 60).serialize(&mut data).unwrap();
        data.extend_from_slice(b"abc");
        let mut reader: &[u8] = &data;
        let deserializer =
            BinaryValueDeserializer::from_reader(&mut reader, DOC_STORE_VERSION).unwrap();
        assert!(matches!(
            deserializer.skip(),
            Err(DeserializeError::CorruptedValue(err)) if err.kind() == io::ErrorKind::UnexpectedEof
        ));
        // Same for an array declaring more elements than it holds.
        let mut data = vec![type_codes::ARRAY_CODE];
        VInt(1 << 60).serialize(&mut data).unwrap();
        let mut reader: &[u8] = &data;
        let deserializer =
            BinaryValueDeserializer::from_reader(&mut reader, DOC_STORE_VERSION).unwrap();
        assert!(deserializer.skip().is_err());
        // And a legacy JSON object cut short.
        #[expect(deprecated)]
        let data = [type_codes::JSON_OBJ_CODE, b'{', b'"', b'a'];
        let mut reader: &[u8] = &data;
        let deserializer =
            BinaryValueDeserializer::from_reader(&mut reader, DOC_STORE_VERSION).unwrap();
        assert!(deserializer.skip().is_err());
    }

    #[test]
    fn test_ignored_value_skips_nested_values() {
        for value in every_kind_of_value() {
            let bytes = with_sentinel(serialize_owned_value((&value).as_value()));
            let mut reader: &[u8] = &bytes;
            let deserializer =
                BinaryValueDeserializer::from_reader(&mut reader, DOC_STORE_VERSION).unwrap();
            IgnoredValue::deserialize(deserializer).unwrap();
            let deserializer =
                BinaryValueDeserializer::from_reader(&mut reader, DOC_STORE_VERSION).unwrap();
            assert_eq!(deserializer.deserialize_u64().unwrap(), 987_654);
        }
    }

    /// A document of `values`, field `i` holding `values[i]`.
    fn serialize_doc(values: &[OwnedValue]) -> Vec<u8> {
        let mut bytes = Vec::new();
        VInt(values.len() as u64).serialize(&mut bytes).unwrap();
        for (i, value) in values.iter().enumerate() {
            Field::from_field_id(i as u32)
                .serialize(&mut bytes)
                .unwrap();
            bytes.extend(serialize_owned_value(value.as_value()));
        }
        bytes
    }

    /// Keeps the field `KEEP` and skips every other one.
    struct KeepOne<const KEEP: u32>(Vec<(Field, Option<OwnedValue>)>);

    impl<const KEEP: u32> DocumentDeserialize for KeepOne<KEEP> {
        fn deserialize<'de, D>(mut deserializer: D) -> Result<Self, DeserializeError>
        where D: DocumentDeserializer<'de> {
            let mut fields = Vec::new();
            while let Some(entry) = deserializer
                .next_field_or_skip::<OwnedValue, _>(|field| field.field_id() == KEEP)?
            {
                fields.push(entry);
            }
            Ok(Self(fields))
        }
    }

    #[test]
    fn test_next_field_or_skip() {
        let values = every_kind_of_value();
        let bytes = serialize_doc(&values);
        for keep in [1u32, 12, 14] {
            let mut reader: &[u8] = &bytes;
            let deserializer =
                BinaryDocumentDeserializer::from_reader(&mut reader, DOC_STORE_VERSION).unwrap();
            let fields = match keep {
                1 => KeepOne::<1>::deserialize(deserializer).unwrap().0,
                12 => KeepOne::<12>::deserialize(deserializer).unwrap().0,
                _ => KeepOne::<14>::deserialize(deserializer).unwrap().0,
            };
            assert!(reader.is_empty());
            assert_eq!(fields.len(), values.len());
            for (i, (field, value)) in fields.into_iter().enumerate() {
                assert_eq!(field.field_id(), i as u32);
                if i as u32 == keep {
                    assert_eq!(value.as_ref(), Some(&values[i]));
                } else {
                    assert!(value.is_none());
                }
            }
        }
    }

    /// A document deserializer that only provides `next_field`, to exercise the provided
    /// `next_field_or_skip`.
    struct NextFieldOnly<'de, R>(BinaryDocumentDeserializer<'de, R>);

    impl<'de, R: io::BufRead> DocumentDeserializer<'de> for NextFieldOnly<'de, R> {
        fn size_hint(&self) -> usize {
            self.0.size_hint()
        }
        fn next_field<V: ValueDeserialize>(
            &mut self,
        ) -> Result<Option<(Field, V)>, DeserializeError> {
            self.0.next_field()
        }
    }

    #[test]
    fn test_next_field_or_skip_provided_method() {
        let values = every_kind_of_value();
        let bytes = serialize_doc(&values);
        let mut reader: &[u8] = &bytes;
        let deserializer = NextFieldOnly(
            BinaryDocumentDeserializer::from_reader(&mut reader, DOC_STORE_VERSION).unwrap(),
        );
        let fields = KeepOne::<14>::deserialize(deserializer).unwrap().0;
        assert_eq!(fields.len(), values.len());
        for (i, (_, value)) in fields.into_iter().enumerate() {
            if i == 14 {
                assert_eq!(value.as_ref(), Some(&values[14]));
            } else {
                assert!(value.is_none());
            }
        }
    }

    /// Collects strings through `visit_str` only; an owned string is an error.
    #[derive(Default)]
    struct BorrowedStrings(std::cell::RefCell<Vec<String>>);

    impl ValueVisitor for &BorrowedStrings {
        type Value = ();
        fn visit_str(&self, val: &str) -> Result<(), DeserializeError> {
            self.0.borrow_mut().push(val.to_string());
            Ok(())
        }
        fn visit_string(&self, _val: String) -> Result<(), DeserializeError> {
            Err(DeserializeError::custom("an owned string was handed over"))
        }
        fn visit_array<'de, A>(&self, mut access: A) -> Result<(), DeserializeError>
        where A: ArrayAccess<'de> {
            while access.next_element::<BorrowedStringsValue>()?.is_some() {}
            Ok(())
        }
    }

    thread_local! {
        static BORROWED: BorrowedStrings = BorrowedStrings::default();
    }

    struct BorrowedStringsValue;

    impl ValueDeserialize for BorrowedStringsValue {
        fn deserialize<'de, D>(deserializer: D) -> Result<Self, DeserializeError>
        where D: ValueDeserializer<'de> {
            BORROWED.with(|b| deserializer.deserialize_any(b))?;
            Ok(Self)
        }
    }

    #[test]
    fn test_visit_str_borrows_strings() {
        let value = OwnedValue::Array(vec![
            OwnedValue::Str("one".to_string()),
            OwnedValue::Array(vec![OwnedValue::Str("two".to_string())]),
            OwnedValue::Str(String::new()),
        ]);
        let bytes = serialize_owned_value((&value).as_value());
        // From a slice and from the doc store's `OwnedBytes`.
        let mut slice: &[u8] = &bytes;
        BorrowedStringsValue::deserialize(
            BinaryValueDeserializer::from_reader(&mut slice, DOC_STORE_VERSION).unwrap(),
        )
        .unwrap();
        let mut owned_bytes = common::OwnedBytes::new(bytes.clone());
        BorrowedStringsValue::deserialize(
            BinaryValueDeserializer::from_reader(&mut owned_bytes, DOC_STORE_VERSION).unwrap(),
        )
        .unwrap();
        assert!(owned_bytes.is_empty());
        let seen = BORROWED.with(|b| b.0.take());
        assert_eq!(seen, ["one", "two", "", "one", "two", ""]);
    }

    #[test]
    fn test_visit_str_rejects_invalid_utf8() {
        let mut data = vec![type_codes::TEXT_CODE];
        VInt(2).serialize(&mut data).unwrap();
        data.extend_from_slice(&[0xff, 0xfe]);
        let mut slice: &[u8] = &data;
        let res = BorrowedStringsValue::deserialize(
            BinaryValueDeserializer::from_reader(&mut slice, DOC_STORE_VERSION).unwrap(),
        );
        assert!(matches!(res, Err(DeserializeError::CorruptedValue(_))));
        // The owned path reports the same error kind.
        let mut slice: &[u8] = &data;
        let res = <String as ValueDeserialize>::deserialize(
            BinaryValueDeserializer::from_reader(&mut slice, DOC_STORE_VERSION).unwrap(),
        );
        assert!(matches!(res, Err(DeserializeError::CorruptedValue(_))));
    }

    #[test]
    fn test_store_reader_get_with_next_field_or_skip() {
        use crate::schema::{Schema, STORED, TEXT};
        use crate::{Index, IndexWriter};
        let mut schema_builder = Schema::builder();
        let title = schema_builder.add_text_field("title", TEXT | STORED);
        let body = schema_builder.add_text_field("body", TEXT | STORED);
        let index = Index::create_in_ram(schema_builder.build());
        let mut writer: IndexWriter = index.writer_for_tests().unwrap();
        writer
            .add_document(doc!(title => "the title", body => "a long body", title => "again"))
            .unwrap();
        writer.commit().unwrap();
        let searcher = index.reader().unwrap().searcher();
        let store = searcher.segment_reader(0).get_store_reader(0).unwrap();
        let fields = store.get::<KeepOne<0>>(0).unwrap().0;
        assert_eq!(
            fields,
            vec![
                (title, Some(OwnedValue::Str("the title".to_string()))),
                (body, None),
                (title, Some(OwnedValue::Str("again".to_string()))),
            ]
        );
    }
}
