<!--
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# NIXL Code style

## Naming Conventions

* **Lower camel case** (e.g., `myVariable`):
  * Type names - classes, structs, unions (e.g., `myClass`, `dataPacket`)
  * Template parameters (e.g., `template <typename dataType>`)
  * Class/struct members - public and protected data members (e.g., `myField`)
  * Functions - both member and non-member (e.g., `getValue()`, `processCompletions()`)
* **Snake case** (e.g., `my_variable`):
  * Variables - function arguments, local variables, global variables, and constants
    (e.g., `my_var`, `constexpr int default_port = 8080`)
  * Namespaces (e.g., `namespace nixl_utils`)
  * Type aliases with `_t` suffix (e.g., `using test_params_t = std::vector<int>`)
  * Enum class names with `_t` suffix (e.g., `enum class status_t`)
  * File names (e.g., `my_backend.h`, `data_processor.cpp`)
* **Upper snake case** (e.g., `MY_CONSTANT`):
  * Enum values (e.g., `SUCCESS`, `ERROR_TIMEOUT`)
  * Preprocessor macros (e.g., `#define MAX_BUFFER_SIZE 1024`)
  * Header guards (e.g., `#ifndef NIXL_BACKEND_H`)

## Class Design

### Member Declaration Order

* Class members should be declared in the following order to improve readability:
  1. **public** section first
  2. **protected** section second
  3. **private** section last

* Within each access level section, group declarations logically:
  1. Type definitions and nested classes
  2. Static member variables
  3. Constructors, assignment operators, and destructor
  4. Member functions
  5. Data members

### Private Member Naming

* Private class data members must use a trailing underscore suffix (e.g., `memberName_`)
* This convention clearly distinguishes private implementation details from public interface
* Example:

  ```cpp
  class plugin {
  public:
      explicit plugin(int id);

      [[nodiscard]] int
      getId() const;

  private:
      int id_;
      std::string name_;
  };
  ```

### Encapsulation

* Prefer private data members, including in test fixtures; avoid `protected` data members and new `friend` declarations
* Plain data structs, such as parameter or descriptor structs, may have public members
* Prefer plain members constructed in the constructor over `std::unique_ptr` members when nothing requires dynamic lifetime

## File Organization

### File Headers

* All source files must begin with the SPDX license header
* Example:

  ```cpp
  /*
   * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   * SPDX-License-Identifier: Apache-2.0
   */
  ```

### Header Guards

* Use traditional `#ifndef`/`#define` header guards (not `#pragma once`)
* Header guard names should be upper snake case based on the file path
* Path mapping: Add a `NIXL_` project prefix, convert the entire path to upper snake case (replacing `/` and `.` with `_`), e.g., `src/utils/ucx/backend.h` → `NIXL_SRC_UTILS_UCX_BACKEND_H`
* Example:

  ```cpp
  #ifndef NIXL_SRC_UTILS_UCX_BACKEND_H
  #define NIXL_SRC_UTILS_UCX_BACKEND_H

  // ... header contents ...

  #endif  // NIXL_SRC_UTILS_UCX_BACKEND_H
  ```

### Includes

* Include what you use (for example, `<optional>` for `std::optional`) instead of relying on transitive includes
* Put a type shared across files in its own header
* Include a header only in the source file when only the implementation needs it, not in its own header
* When a source file and its own header both need an include, put it only in the header
* Remove unused includes

## Formatting

### Line Length

* Maximum line length is **100 characters**
* Break long lines appropriately to stay within this limit

### Indentation

* Use **4 spaces** for indentation (no tabs)
* Continuation lines should be indented by 4 spaces
* Namespace content should be indented (inner namespace indentation)

### Function Declarations

* Return type should be on a separate line from the function name
* If the function signature exceeds 100 characters, parameters break to one per line
* Example:

  ```cpp
  nixl_status_t
  processCompletions(int timeout_ms); // Fits on one line

  void
  myFunction() {
      // Implementation
  }

  // When signature exceeds 100 chars, parameters go one per line
  void
  createConnectionWithAuthenticationAndRetry(
      const std::string &host,
      int port,
      int timeout_ms,
      bool use_ssl);
  ```

### Function Calls

* If the function call exceeds 100 characters, arguments break to one per line
* Example:

  ```cpp
  processData(value); // Fits on one line

  // When call exceeds 100 chars, arguments go one per line
  createConnectionWithAuthenticationAndRetry(
      "localhost",
      8080,
      5000,
      true);
  ```

### Braces

* Opening brace on the same line for most constructs (functions, if, else, loops, try, catch, etc.)
* The `catch` keyword goes on a new line (not on same line as `}` from try block)
* Example:

  ```cpp
  void
  myFunction() {
      if (condition) {
          // code
      } else {
          // code
      }

      try {
          // code
      }
      catch (const std::exception &e) {
          // catch on new line, brace on same line as catch
      }
  }
  ```

* Braces are **required** around every control statement (`if`/`else`/`for`/`while`/`do`).
* Empty functions/blocks can be on single line: `void empty() {}` / `while (poll()) {}`

### Switch Statements

* Case labels are **not indented** relative to the switch statement
* Avoid using `default` when switching on enum types - handle all cases explicitly to enable compiler warnings when new enum values are added
* Example:

  ```cpp
  // For enum class - avoid default to get compiler warnings for unhandled cases
  switch (status) {
  case status_t::SUCCESS: // case label aligned with switch
      handleSuccess();
      break;
  case status_t::ERROR:
      handleError();
      break;
  case status_t::PENDING:
      handlePending();
      break;
  // No default - compiler will warn if new enum values are added
  }

  // For non-enum types, default is acceptable
  switch (value) {
  case 1:
      handleOne();
      break;
  default:
      handleOther();
      break;
  }
  ```

### Parentheses

* **No space** before parentheses in function calls and declarations
* **Space required** before parentheses in control statements (`if`, `if constexpr`, `for`, `while`, `switch`, `catch`)
* Example:

  ```cpp
  void
  myFunction(int arg);    // Correct - no space before (

  myFunction(value);      // Correct - no space before (

  if (condition) {        // Correct - space before ( for control statement
      for (int i = 0; i < 10; i++) {
          processItem(i); // Correct - no space before (
      }
  }

  void function (arg);    // Incorrect - space before (
  if(condition) {         // Incorrect - missing space before (
  ```

### Pointer and Reference Alignment

* Pointers and references are **right-aligned** - the `*`, `&`, and `&&` are placed next to the variable name, not the type
* Example:

  ```cpp
  int *ptr;                // Correct - asterisk next to variable
  int &ref = value;        // Correct - ampersand next to variable
  int &&rref = getValue(); // Correct - double ampersand next to variable
  const char *str;         // Correct

  int* ptr;                // Avoid - asterisk next to type
  int & ref = value;       // Avoid - spaces around ampersand
  int&& rref = getValue(); // Avoid - no space before variable
  ```

### Constructor Initializers

* Constructor initializer lists break before the colon
* Example:

  ```cpp
  class myClass
      : public baseClass {
  public:
      myClass(int id, std::string name)
          : id_(id),
            name_(std::move(name)) {
          // Constructor body
      }

  private:
      int id_;
      std::string name_;
  };
  ```

## Comments

### Documentation Comments

* Use Doxygen-style block comments (`/** ... */`) for documenting public APIs, classes, functions, and types
* Include `@brief`, `@param`, `@return`, and other Doxygen tags as appropriate
* Example:

  ```cpp
  /**
   * @brief Process completions on active data rails
   * @param timeout Timeout duration
   * @return NIXL_SUCCESS if completions processed, error code on failure
   */
  [[nodiscard]] nixl_status_t
  processCompletions(std::chrono::milliseconds timeout);
  ```

### Inline Comments

* Use `///<` for trailing Doxygen documentation (enum values, struct/class members)
* Use `//` for regular code comments and explanatory notes (non-Doxygen)
* Example:

  ```cpp
  enum class status_t {
      SUCCESS,           ///< Operation completed successfully
      ERROR_TIMEOUT,     ///< Operation timed out
      ERROR_INVALID,     ///< Invalid parameter
  };

  // Initialize connection state (regular comment, not documentation)
  auto state = connection_state_t::DISCONNECTED;
  ```

### Python Docstrings

* Document public Python modules, classes, methods, and functions according to [PEP 257](https://peps.python.org/pep-0257/) using [Google-style docstrings](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) for structured sections
* Make the docstring the first statement in the documented object
* Start with a concise summary and include `Args:`, `Returns:`, `Raises:`, `Examples:`, and `Notes:` sections when applicable
* Keep types and defaults in the Python signature rather than duplicating them in parameter descriptions
* Example:

  ```python
  def connect(host: str, timeout_s: float = 10.0) -> Connection:
      """Connect to a remote agent.

      Args:
          host: Hostname or address of the remote agent.
          timeout_s: Maximum time to wait for the connection.

      Returns:
          The established connection.

      Raises:
          ConnectionError: If the remote agent cannot be reached.
      """
  ```

## General Coding Practices

* Follow the existing style of the file or module you modify
* Use descriptive names for variables, functions, and classes
* Comment complex logic, but do not add comments that only restate self-explanatory code
* Comments describe intent, not how other code modifies a member, because such comments go stale
* Declare a variable where it is first assigned, `const` when it is not reassigned; avoid early declarations and initial values (`= nullptr`, `{}`) that are overwritten before use
* Parenthesize expressions that mix shift, bitwise, and ternary operators
* Prefer clarity over cleverness

### Prefer Functions over Macros

* Prefer `constexpr` functions, `inline` functions, or templates over preprocessor macros
* Functions provide type safety, scoping, and debugging support that macros lack
* Use macros only when absolutely necessary (e.g., conditional compilation, stringification)
* Example:

  ```cpp
  // Preferred
  constexpr int
  square(int x) {
      return x * x;
  }

  template<typename T>
  T
  max(T a, T b) {
      return (a > b) ? a : b;
  }

  // Avoid
  #define SQUARE(x) ((x) * (x))
  #define MAX(a, b) ((a) > (b) ? (a) : (b))
  ```

### Anonymous Namespaces

* In implementation files (.cpp), prefer anonymous namespaces over `static` for file-local classes and functions
* Anonymous namespaces provide better type safety and clearer intent for internal linkage
* Do not use anonymous namespaces in header files - use `inline` functions or named namespaces instead
* Define file-local helpers before their first use instead of forward-declaring them
* Example:

  ```cpp
  // Preferred
  namespace {
      void
      helperFunction() {
          // Implementation
      }

      class internalHelper {
          // Implementation
      };
  }

  // Avoid
  static void
  helperFunction() {
      // Implementation
  }
  ```

### Type Deduction with `auto`

* Use `auto` for variable declarations when the type is obvious from the initializer or when dealing with verbose type names
* This improves readability and maintainability, especially with complex template types
* Example:

  ```cpp
  // Preferred
  auto iter = myContainer.begin();
  auto result = std::make_unique<complexType>(args);
  auto lambda = [](int x) { return x * 2; };

  // Avoid when type is verbose but intent is clear
  std::map<std::string, std::vector<std::shared_ptr<myWidget>>>::iterator iter = myContainer.begin();
  ```

### Override Specifier

* Always explicitly mark virtual methods that override base class methods with the `override` specifier
* This enables compile-time verification of the override relationship and prevents subtle bugs
* Example:

  ```cpp
  class derivedClass : public baseClass {
  public:
      void
      process() override; // Clearly indicates this overrides baseClass::process()

      int
      calculate(double x) const override; // Prevents typos in signature
  };
  ```

## Language and Library Usage

### C++20 Guidelines

NIXL is a C++20 project and follows the [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines) where appropriate:

* Use modern C++ features such as `auto`, range-based loops, structured bindings, and `std::optional`
* Manage resources with RAII through constructors and destructors
* Use smart pointers (`std::unique_ptr`, `std::shared_ptr`) for ownership
* Mark methods and variables `const` when appropriate

### STL and Abseil Usage

* **Prefer STL types** as the primary choice: standard containers (`std::vector`, `std::unordered_map`), modern utilities (`std::optional`, `std::variant`, `std::string_view`), and algorithms from `<algorithm>` and `<numeric>`
* **Fall back to Abseil** when STL lacks required functionality: `absl::StrFormat`, `absl::flat_hash_map`, and Abseil logging utilities (integrated with NIXL logging)
* **Never expose Abseil in public APIs:** keep Abseil types internal to implementation files, use only STL types in agent and plugin public APIs, and convert between Abseil and STL types at API boundaries

## Error Handling

* **Constructors and internal control-path helpers** may throw exceptions (`std::runtime_error`, `std::invalid_argument`, or custom exceptions)
* **Public C++ API methods** (for example, `nixlAgent` methods) and **data-path code** return `nixl_status_t`; data-path code avoids exceptions
* Error messages state the actual limit or value that caused the error

## Logging

Use the NIXL logging macros at the level that matches the event:

* `NIXL_FATAL`: unrecoverable errors; logs the message and terminates the process
* `NIXL_ERROR`: errors that fail the current operation without terminating the process (system failures, resource exhaustion, operations that cannot continue)
* `NIXL_WARN`: warning conditions that do not prevent operation but indicate problems (deprecated API usage, performance degradation, recoverable errors, fallback behavior, suboptimal configurations)
* `NIXL_INFO`: informational messages about normal operation (initialization complete, configuration loaded, major state changes, connections established/closed, module lifecycle events)
* `NIXL_DEBUG`: detailed debugging information for development (function entry/exit, intermediate values, algorithm decisions, variable states, decision branches)
* `NIXL_TRACE`: very detailed trace information for deep debugging (per-packet processing, memory allocations, lock acquisitions, low-level operations, fine-grained timing); stripped from release builds

<!-- path-filter test: docs-only change, do not merge -->
