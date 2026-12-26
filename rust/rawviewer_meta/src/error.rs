use std::fmt;

#[derive(Debug)]
pub struct MetaError(pub String);

impl fmt::Display for MetaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MetaError {}

impl From<std::io::Error> for MetaError {
    fn from(value: std::io::Error) -> Self {
        MetaError(value.to_string())
    }
}

pub type Result<T> = std::result::Result<T, MetaError>;

pub fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(MetaError(msg.into()))
}
